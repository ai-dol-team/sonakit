from functools import partial
from time import monotonic

from anyio import fail_after
from fastapi import APIRouter, Request, Response

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.openapi import IMAGE_ERROR_RESPONSES, ErrorResponse
from sonakit.core.resources import get_scheduler, request_deadline, run_until_disconnect, run_work
from sonakit.media.images import AGE_PHOTO_FORMATS, prepare_image

from .models import MinorScreeningResponse
from .remote import fetch_image, validate_url
from .service import screen_image
from .sources import RAW_MEDIA_TYPES, Base64Source, URLSource, read_source

router = APIRouter()


@router.post(
    "/screen",
    response_model=MinorScreeningResponse,
    operation_id="screen_image_for_minors",
    summary="Screen an image for possible minors",
    description=(
        "Upload a static JPEG, PNG, WebP or supported HEIC/HEIF primary photo. "
        "Send one multipart file, a binary body, or a JSON Base64/HTTPS source. "
        "HTTPS on port 443 is accepted from any public domain or public address. "
        "The URL must respond directly without a redirect. "
        "The format is detected from the file contents. Export a Live Photo key photo "
        "or convert ProRAW/DNG and unsupported encodings to JPEG. Resize photos above "
        "40 megapixels with default settings. Inference runs locally. Returns "
        "minor_suspected, no_minor_detected or unknown. No face, uncertain age and incomplete "
        "analysis never imply adulthood. Coverage is limited to detected faces, excluding "
        "unseen/back-facing people. The heuristic policy is uncalibrated; this is "
        "not proof of actual age or an identity verification service."
    ),
    responses={
        **IMAGE_ERROR_RESPONSES,
        200: {
            "description": "Analysis result, including unknown on processing timeout.",
        },
        400: {
            "model": ErrorResponse,
            "description": "Invalid image source, forbidden URL, or invalid photo.",
        },
        408: {"model": ErrorResponse, "description": "Image upload exceeded its time budget."},
        413: {"model": ErrorResponse, "description": "Photo exceeds upload or decoder limits."},
        415: {"model": ErrorResponse, "description": "Unsupported photo format or encoding."},
        502: {"model": ErrorResponse, "description": "Could not download a remote image."},
        504: {"model": ErrorResponse, "description": "The remote source deadline expired."},
        503: {
            "model": ErrorResponse,
            "description": "Busy, unavailable or failed local inference.",
            "headers": {
                "Retry-After": {
                    "description": "Wait before retrying a transient busy response.",
                    "schema": {"type": "integer"},
                },
            },
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                **{media: {} for media in sorted(RAW_MEDIA_TYPES)},
                "application/json": {
                    "schema": {
                        "type": "object",
                        "required": ["source"],
                        "additionalProperties": False,
                        "properties": {
                            "source": {
                                "oneOf": [
                                    Base64Source.model_json_schema(),
                                    URLSource.model_json_schema(),
                                ],
                            }
                        },
                    }
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "One static JPEG, PNG, WebP, or HEIC/HEIF photo",
                            }
                        },
                        "additionalProperties": False,
                    },
                    "encoding": {
                        "file": {
                            "contentType": (
                                "image/jpeg, image/png, image/webp, image/heic, image/heif, "
                                "application/octet-stream"
                            ),
                        }
                    },
                },
            },
        },
    },
)
async def screen(request: Request) -> MinorScreeningResponse | Response:
    settings = get_settings()
    deadline = request_deadline(request)
    try:
        with fail_after(max(0.0, deadline - monotonic())):
            source = await read_source(request, settings.max_upload_bytes)
    except TimeoutError:
        raise CapabilityError("age_upload_timeout", "Image upload timed out.", 408) from None

    async def process() -> MinorScreeningResponse:
        if isinstance(source, URLSource):
            url = validate_url(source.url)
            scheduler = get_scheduler()
            # Include the transient bytearray-to-bytes copy during the download.
            async with scheduler.stage(
                "image_download",
                memory=2 * settings.max_upload_bytes,
                connections=1,
                fds=1,
                deadline=deadline,
            ) as acquisition:
                remaining = max(0, deadline - monotonic())
                try:
                    with fail_after(remaining):
                        data = await fetch_image(url, settings.max_upload_bytes, remaining)
                except TimeoutError:
                    raise CapabilityError(
                        "image_url_timeout", "Image download timed out.", 504
                    ) from None
                acquisition.finish_stage()
                acquisition.reduce(memory=len(data), connections=0, fds=0)
                acquisition.account_buffer(len(data))
                return await _screen_source(request, data, deadline)
        input_lease = request.scope.get("state", {}).get("resource_input_lease")
        if input_lease is not None:
            input_lease.reduce(memory=len(source), disk=0, fds=0)
            input_lease.account_buffer(len(source))
        return await _screen_source(request, source, deadline)

    return await run_until_disconnect(request, process)


async def _screen_source(request: Request, data: bytes, deadline: float) -> MinorScreeningResponse:
    prepared = await run_work(
        request,
        partial(prepare_image, data, allowed=AGE_PHOTO_FORMATS),
        kind="image_probe",
        memory=2 * len(data),
        deadline=deadline,
    )
    try:
        memory = 128 * 1024 * 1024 + prepared.pixels * (
            32 if prepared.needs_extra_decode_memory else 24
        )
        return await run_work(
            request,
            partial(screen_image, prepared, deadline=deadline),
            kind="image_minor_screening",
            memory=memory,
            deadline=deadline,
        )
    finally:
        prepared.close()
