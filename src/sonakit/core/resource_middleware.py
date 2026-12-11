"""Reserve ingress before FastAPI parses multipart bodies."""

from __future__ import annotations

from contextlib import AsyncExitStack
from time import monotonic

import structlog
from anyio import fail_after
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError, ImageTooLargeError, capability_error_response
from sonakit.core.request_body import (
    IMAGE_SOURCE_JSON_OVERHEAD_BYTES,
    MULTIPART_OVERHEAD_BYTES,
    base64_data_limit,
    declared_body_length,
)
from sonakit.core.resources import IO_IDLE_SECONDS, get_scheduler

logger = structlog.get_logger(__name__)

AGE_ESTIMATION_PATH = "/api/v1/image/age/estimate"


class ResourceMiddleware:
    def __init__(self, app: ASGIApp, paths: frozenset[str]) -> None:
        self.app = app
        self.paths = paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or path not in self.paths:
            await self.app(scope, receive, send)
            return

        settings = get_settings()
        video = path == "/api/v1/video/thumbnail"
        timeout_seconds = (
            settings.video_thumbnail_total_timeout_seconds
            if video
            else settings.image_request_timeout_seconds
        )
        state = scope.setdefault("state", {})
        state["resource_response_leases"] = []
        request = Request(scope)
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        limit = self._body_limit(path, media_type, settings.max_upload_bytes)
        async with AsyncExitStack() as stack:
            try:
                if path == AGE_ESTIMATION_PATH:
                    values = request.headers.getlist("x-request-timeout-ms")
                    if values:
                        value = values[0]
                        if (
                            len(values) != 1
                            or len(value) > 9
                            or not value.isascii()
                            or not value.isdecimal()
                            or int(value) == 0
                        ):
                            raise CapabilityError(
                                "invalid_request_timeout",
                                "X-Request-Timeout-Ms must be a positive integer.",
                            )
                        timeout_seconds = min(timeout_seconds, int(value) / 1000)
                deadline = monotonic() + timeout_seconds
                state["resource_deadline"] = deadline
                length = declared_body_length(request.headers.getlist("content-length"), limit)
                reserved = length if length is not None else limit
                # ASGI chunks plus the assembled body can coexist briefly.
                spool = (
                    reserved
                    if media_type == "multipart/form-data" and path != AGE_ESTIMATION_PATH
                    else 0
                )
                lease = await stack.enter_async_context(
                    get_scheduler().stage(
                        "upload",
                        connections=1,
                        fds=1 + int(bool(spool)),
                        memory=2 * reserved,
                        disk=spool,
                        deadline=deadline,
                    )
                )
            except CapabilityError as exc:
                if path == AGE_ESTIMATION_PATH and exc.code == "resource_busy":
                    logger.warning(
                        "resource.ingress_rejected",
                        path=path,
                        code=exc.code,
                        reason=exc.reason,
                    )
                response = capability_error_response(
                    exc, getattr(request.state, "request_id", None)
                )
                await response(scope, receive, send)
                return

            state["resource_input_lease"] = lease
            received = 0
            finished = False

            async def bounded_receive() -> Message:
                nonlocal received, finished
                if finished:
                    return await receive()
                try:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    with fail_after(min(IO_IDLE_SECONDS, remaining)):
                        message = await receive()
                except TimeoutError:
                    raise CapabilityError(
                        "upload_timeout", "The upload deadline expired.", 408
                    ) from None
                if message["type"] == "http.request":
                    received += len(message.get("body", b""))
                    if received > limit:
                        raise ImageTooLargeError("The request exceeds the body size limit.")
                    finished = not message.get("more_body", False)
                    if length is not None and (
                        received > length or (finished and received != length)
                    ):
                        raise CapabilityError(
                            "invalid_upload", "The request length does not match Content-Length."
                        )
                    if finished:
                        lease.finish_stage()
                        lease.reduce(connections=0, fds=int(bool(spool)), memory=2 * received)
                        # Account for overlap with the final payload.
                        lease.account_buffer(received)
                return message

            try:
                await self.app(scope, bounded_receive, send)
            finally:
                for response_lease in state["resource_response_leases"]:
                    response_lease.release()

    @staticmethod
    def _body_limit(path: str, media_type: str, maximum: int) -> int:
        if path == AGE_ESTIMATION_PATH:
            if media_type == "application/json":
                return base64_data_limit(maximum) + IMAGE_SOURCE_JSON_OVERHEAD_BYTES
            return maximum + (
                MULTIPART_OVERHEAD_BYTES if media_type == "multipart/form-data" else 0
            )
        if path == "/api/v1/video/thumbnail":
            return 8192
        if path == "/api/v1/qrcode/generate":
            return 32 * 1024
        return maximum + MULTIPART_OVERHEAD_BYTES
