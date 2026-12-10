from functools import partial

from anyio import CancelScope, create_task_group, fail_after, to_thread
from anyio.lowlevel import RunVar
from fastapi import APIRouter, Request, Response

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.openapi import IMAGE_ERROR_RESPONSES, ErrorResponse
from sonakit.media.images import AGE_PHOTO_FORMATS, prepare_image

from .admission import AgeAdmission
from .models import AgeDetectionResponse
from .service import detect_image
from .upload import read_image_upload

router = APIRouter()
_admission: RunVar[AgeAdmission] = RunVar("age_admission")


async def _cancel_on_disconnect(request: Request, scope: CancelScope) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


@router.post(
    "/detect",
    response_model=AgeDetectionResponse,
    summary="Estimate minor risk in all detected faces using local models",
    description=(
        "Upload a static JPEG, PNG, WebP or supported HEIC/HEIF primary photo. "
        "The format is detected from the file contents. Export a Live Photo key photo "
        "or convert ProRAW/DNG and unsupported encodings to JPEG. Resize photos above "
        "40 megapixels with default settings. All inference is local and offline. Returns "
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
        400: {"model": ErrorResponse, "description": "Damaged, animated or multi-photo input."},
        408: {"model": ErrorResponse, "description": "Image upload exceeded its time budget."},
        413: {"model": ErrorResponse, "description": "Photo exceeds upload or decoder limits."},
        415: {"model": ErrorResponse, "description": "Unsupported photo format or encoding."},
        503: {
            "model": ErrorResponse,
            "description": "Busy, unavailable or failed local inference.",
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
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
                }
            },
        },
    },
)
async def detect(request: Request) -> AgeDetectionResponse | Response:
    settings = get_settings()
    admission = _admission.get(None)
    if admission is None:
        admission = AgeAdmission(settings)
        _admission.set(admission)
    with admission.upload_slot():
        try:
            with fail_after(settings.age_upload_timeout_seconds):
                data = await read_image_upload(request, settings.max_upload_bytes)
        except TimeoutError:
            raise CapabilityError("age_upload_timeout", "Image upload timed out.", 408) from None
        try:
            prepared = await to_thread.run_sync(
                partial(prepare_image, allowed=AGE_PHOTO_FORMATS),
                data,
                limiter=admission.worker_threads,
            )
        except MemoryError:
            raise CapabilityError(
                "age_busy", "Insufficient memory to inspect the photo.", 503
            ) from None
    try:
        result = None
        error = None
        async with create_task_group() as tasks:
            tasks.start_soon(_cancel_on_disconnect, request, tasks.cancel_scope)
            try:
                result = await admission.run(
                    lambda _: detect_image(prepared),
                    data,
                    prepared.pixels,
                    extra_decode_memory=prepared.needs_extra_decode_memory,
                )
            except Exception as exc:
                error = exc
            finally:
                tasks.cancel_scope.cancel()
        if error is not None:
            raise error
        return result if result is not None else Response(status_code=499)
    finally:
        prepared.close()
