from functools import partial
from time import monotonic

from anyio import CapacityLimiter, fail_after, to_thread
from anyio.lowlevel import RunVar
from fastapi import APIRouter, Request

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.openapi import IMAGE_ERROR_RESPONSES, ErrorResponse

from .models import AgeDetectionResponse
from .service import age_admission_deadline, detect_image
from .upload import read_image_upload

router = APIRouter()
_limiters: RunVar[tuple[int, CapacityLimiter, CapacityLimiter]] = RunVar("age_limiters")


@router.post(
    "/detect",
    response_model=AgeDetectionResponse,
    summary="Estimate minor risk in all detected faces using local models",
    description=(
        "Upload JPEG, PNG or static WebP. All inference is local and offline. Returns "
        "minor_suspected, no_minor_detected or unknown. No face, uncertain age and incomplete "
        "analysis never imply adulthood. Coverage is limited to detected faces, excluding "
        "unseen/back-facing people. The heuristic policy is uncalibrated; this is "
        "not proof of actual age or an identity verification service."
    ),
    responses={
        **IMAGE_ERROR_RESPONSES,
        408: {"model": ErrorResponse, "description": "Image upload exceeded its time budget."},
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
                                "description": "JPEG, PNG or static WebP image",
                            }
                        },
                        "additionalProperties": False,
                    }
                }
            },
        },
    },
)
async def detect(request: Request) -> AgeDetectionResponse:
    settings = get_settings()
    limiters = _limiters.get(None)
    if limiters is None or limiters[0] != settings.age_concurrency:
        limiters = (
            settings.age_concurrency,
            CapacityLimiter(settings.age_concurrency),
            CapacityLimiter(settings.age_concurrency),
        )
        _limiters.set(limiters)
    _, admission, workers = limiters
    queued_at = monotonic()
    try:
        with fail_after(settings.age_queue_timeout_seconds):
            await admission.acquire()
    except TimeoutError:
        raise CapabilityError(
            "age_busy", "Age inference capacity is busy. Retry later.", 503
        ) from None
    remaining_queue_budget = max(
        0.0, settings.age_queue_timeout_seconds - (monotonic() - queued_at)
    )
    try:
        try:
            # Admit before reading/parsing the body, so uploads share the bounded capacity.
            with fail_after(settings.age_upload_timeout_seconds):
                data = await read_image_upload(request, settings.max_upload_bytes)
        except TimeoutError:
            raise CapabilityError("age_upload_timeout", "Image upload timed out.", 408) from None
        token = age_admission_deadline.set(monotonic() + remaining_queue_budget)
        try:
            # Keep the slot until native inference finishes, including on cancellation.
            return await to_thread.run_sync(partial(detect_image, data), limiter=workers)
        finally:
            age_admission_deadline.reset(token)
    finally:
        admission.release()
