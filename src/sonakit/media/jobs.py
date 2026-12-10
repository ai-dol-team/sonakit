"""Schedule image inspection and processing with the shared request budget."""

from collections.abc import Callable
from functools import partial
from typing import TypeVar

from fastapi import Request, Response, UploadFile

from sonakit.core.config import get_settings
from sonakit.core.openapi import ErrorResponse
from sonakit.core.resources import run_until_disconnect, run_work

from .images import PreparedImage, prepare_image

_Result = TypeVar("_Result")
_MIB = 1024 * 1024

# The profiles include decoded images, conversion copies and encoder or model scratch space.
_WORKSPACE_MIB = {"nudity_detect": 128, "nudity_censor": 128}
_BYTES_PER_PIXEL = {"image_watermark": 32, "nudity_censor": 32}
IMAGE_RESOURCE_RESPONSES = {
    408: {"model": ErrorResponse, "description": "The request upload timed out."},
    504: {"model": ErrorResponse, "description": "Image processing exceeded the request deadline."},
    503: {
        "model": ErrorResponse,
        "description": "Shared processing capacity is unavailable within the request budget.",
        "headers": {
            "Retry-After": {
                "description": "Delay in seconds for a transient capacity limit.",
                "schema": {"type": "integer"},
            }
        },
    },
}


async def read_image_file(request: Request, file: UploadFile) -> bytes:
    try:
        data = await file.read(get_settings().max_upload_bytes + 1)
    finally:
        await file.close()
    lease = request.scope.get("state", {}).get("resource_input_lease")
    if lease is not None:
        lease.reduce(memory=len(data), disk=0, fds=0)
        lease.account_buffer(len(data))
    return data


async def run_image_work(
    request: Request,
    data: bytes,
    operation: Callable[[PreparedImage], _Result],
    *,
    kind: str,
) -> _Result | Response:
    async def process() -> _Result:
        prepared = await run_work(
            request, partial(prepare_image, data), kind="image_probe", memory=0
        )
        try:
            bytes_per_pixel = _BYTES_PER_PIXEL.get(kind, 24)
            if prepared.needs_extra_decode_memory:
                bytes_per_pixel += 8
            memory = _WORKSPACE_MIB.get(kind, 96) * _MIB + bytes_per_pixel * prepared.pixels
            return await run_work(
                request,
                partial(operation, prepared),
                kind=kind,
                memory=memory,
                require_on_time=True,
            )
        finally:
            prepared.close()

    return await run_until_disconnect(request, process)
