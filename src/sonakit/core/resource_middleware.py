"""Reserve ingress before FastAPI parses multipart bodies."""

from __future__ import annotations

from time import monotonic

from anyio import fail_after
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError, ImageTooLargeError
from sonakit.core.resources import IO_IDLE_SECONDS, get_scheduler

MINOR_SCREENING_PATH = "/api/v1/image/minor/screen"


class ResourceMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not (
                path.startswith(("/api/v1/image/", "/api/v1/qrcode/"))
                or path == "/api/v1/video/thumbnail"
            )
        ):
            await self.app(scope, receive, send)
            return

        settings = get_settings()
        video = path == "/api/v1/video/thumbnail"
        deadline = monotonic() + (
            settings.video_thumbnail_total_timeout_seconds
            if video
            else settings.image_request_timeout_seconds
        )
        state = scope.setdefault("state", {})
        state["resource_deadline"] = deadline
        state["resource_response_leases"] = []
        request = Request(scope)
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        limit = self._body_limit(path, media_type, settings.max_upload_bytes)
        try:
            length = self._declared_length(request, limit)
            reserved = length if length is not None else limit
            # ASGI chunks plus the assembled body can coexist briefly.
            spool = (
                reserved
                if media_type == "multipart/form-data" and path != MINOR_SCREENING_PATH
                else 0
            )
            async with get_scheduler().stage(
                "upload",
                connections=1,
                fds=1 + int(bool(spool)),
                memory=2 * reserved,
                disk=spool,
                deadline=deadline,
            ) as lease:
                state["resource_input_lease"] = lease
                received = 0
                finished = False

                async def bounded_receive() -> Message:
                    nonlocal received, finished
                    if finished:
                        return await receive()
                    try:
                        with fail_after(max(0, min(IO_IDLE_SECONDS, deadline - monotonic()))):
                            message = await receive()
                    except TimeoutError:
                        raise HTTPException(408, "The upload deadline expired.") from None
                    if message["type"] == "http.request":
                        received += len(message.get("body", b""))
                        if received > limit or (length is not None and received > length):
                            raise HTTPException(413, "The request exceeds the body size limit.")
                        finished = not message.get("more_body", False)
                        if finished:
                            lease.finish_stage()
                            lease.reduce(connections=0, fds=int(bool(spool)), memory=2 * received)
                            # Account for overlap with the final payload.
                            lease.account_buffer(received)
                    return message

                await self.app(scope, bounded_receive, send)
        except CapabilityError as exc:
            response = JSONResponse(
                status_code=exc.status_code,
                content={
                    "code": exc.code,
                    "detail": exc.detail,
                    "request_id": getattr(request.state, "request_id", None),
                    **({"reason": exc.reason} if exc.reason else {}),
                },
                headers={"Retry-After": str(exc.retry_after)}
                if exc.retry_after is not None
                else None,
            )
            await response(scope, receive, send)
        finally:
            for lease in state["resource_response_leases"]:
                lease.release()

    @staticmethod
    def _body_limit(path: str, media_type: str, maximum: int) -> int:
        if path == MINOR_SCREENING_PATH:
            if media_type == "application/json":
                return 4 * ((maximum + 2) // 3) + 4096
            return maximum + (64 * 1024 if media_type == "multipart/form-data" else 0)
        if path == "/api/v1/video/thumbnail":
            return 8192
        if path == "/api/v1/qrcode/generate":
            return 32 * 1024
        return maximum + 64 * 1024

    @staticmethod
    def _declared_length(request: Request, limit: int) -> int | None:
        values = request.headers.getlist("content-length")
        if not values:
            return None
        if len(values) != 1 or not values[0].isascii() or not values[0].isdecimal():
            raise CapabilityError("invalid_upload", "Invalid Content-Length.", 400)
        value = values[0].lstrip("0") or "0"
        maximum = str(limit)
        if len(value) > len(maximum) or (len(value) == len(maximum) and value > maximum):
            raise ImageTooLargeError("The request exceeds the body size limit.")
        return int(value)
