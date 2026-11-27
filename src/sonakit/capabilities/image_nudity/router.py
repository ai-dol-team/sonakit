from __future__ import annotations

from collections.abc import Callable
from functools import partial
from time import monotonic
from typing import Annotated, TypeVar

from anyio import CapacityLimiter, fail_after, to_thread
from anyio.lowlevel import RunVar
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.openapi import (
    IMAGE_BINARY_CONTENT,
    IMAGE_DIMENSION_HEADERS,
    IMAGE_ERROR_RESPONSES,
    ErrorResponse,
)

from .models import DetectionResponse, NudityClass
from .service import censor_image, detect_image, nudity_admission_deadline

router = APIRouter()

_Result = TypeVar("_Result")
_limiters: RunVar[tuple[int, CapacityLimiter, CapacityLimiter]] = RunVar("nudity_limiters")


async def _run_nudity_operation(operation: Callable[[], _Result]) -> _Result:
    settings = get_settings()
    limiters = _limiters.get(None)
    if limiters is None or limiters[0] != settings.nudity_concurrency:
        # RunVar scopes state to the current event loop, including separate TestClients.
        limiters = (
            settings.nudity_concurrency,
            CapacityLimiter(settings.nudity_concurrency),
            CapacityLimiter(settings.nudity_concurrency),
        )
        _limiters.set(limiters)
    _, admission, workers = limiters

    token = nudity_admission_deadline.set(monotonic() + settings.nudity_queue_timeout_seconds)
    try:
        try:
            with fail_after(settings.nudity_queue_timeout_seconds):
                await admission.acquire()
        except TimeoutError as exc:
            raise CapabilityError(
                "nudity_busy",
                "Nudity inference capacity is busy; retry later.",
                503,
            ) from exc

        try:
            # Wait asynchronously before borrowing a dedicated worker slot. Saturated inference
            # requests must not exhaust the shared thread limiter used by other capabilities.
            # Keep the admission token until the worker finishes, including on cancellation.
            # AnyIO copies the absolute deadline into the worker's ContextVar context.
            return await to_thread.run_sync(operation, limiter=workers)
        finally:
            admission.release()
    finally:
        nudity_admission_deadline.reset(token)


MinScore = Annotated[
    float,
    Form(
        ge=0.25,
        le=1,
        description=(
            "Minimum region confidence. NudeNet filters low-confidence predictions internally, "
            "so values below 0.25 are not supported."
        ),
    ),
]
DetectionClasses = Annotated[
    list[NudityClass] | None,
    Form(
        min_length=1,
        max_length=18,
        description=(
            "Optional categories; repeat this form field for multiple values. "
            "Omit to return all detected categories."
        ),
    ),
]
CensorClasses = Annotated[
    list[NudityClass] | None,
    Form(
        min_length=1,
        max_length=18,
        description=(
            "Categories to black out; repeat this field for multiple values. "
            "Defaults to FEMALE_GENITALIA_EXPOSED, MALE_GENITALIA_EXPOSED, "
            "FEMALE_BREAST_EXPOSED, BUTTOCKS_EXPOSED, and ANUS_EXPOSED."
        ),
    ),
]
NUDITY_ERROR_RESPONSES = {
    **IMAGE_ERROR_RESPONSES,
    503: {
        "model": ErrorResponse,
        "description": "Inference capacity is busy or the model runtime is unavailable.",
    },
}


@router.post(
    "/detect",
    response_model=DetectionResponse,
    summary="Detect body regions in an image",
    description=(
        "Detect NudeNet body-region categories in a JPEG, PNG, or static WebP image. "
        "Returns region confidence and pixel coordinates after EXIF orientation. "
        "An empty detections list is a successful result, not proof the image is safe. "
        "This endpoint does not make an image-level moderation decision."
    ),
    responses=NUDITY_ERROR_RESPONSES,
)
async def detect(
    file: Annotated[UploadFile, File(description="JPEG, PNG, or static WebP image")],
    min_score: MinScore = 0.5,
    classes: DetectionClasses = None,
) -> DetectionResponse:
    data = await file.read(get_settings().max_upload_bytes + 1)
    return await _run_nudity_operation(
        partial(detect_image, data, min_score=min_score, classes=classes),
    )


@router.post(
    "/censor",
    response_class=Response,
    summary="Black out selected body regions in an image",
    description=(
        "Detect and fill selected region boxes with opaque black pixels in memory. "
        "Preserves the source JPEG, PNG, or WebP format and EXIF-oriented dimensions, "
        "and removes source metadata. Only five exposed sensitive categories are censored "
        "by default; faces and other categories require explicit selection. "
        "Detection may miss regions, so the output is not a guarantee of complete redaction."
    ),
    responses={
        200: {
            "description": "Image in its source format, including when no regions matched.",
            "content": IMAGE_BINARY_CONTENT,
            "headers": {
                **IMAGE_DIMENSION_HEADERS,
                "X-Censored-Count": {
                    "description": "Number of detected boxes censored, not a person count.",
                    "schema": {"type": "integer", "minimum": 0},
                },
            },
        },
        **NUDITY_ERROR_RESPONSES,
    },
)
async def censor(
    file: Annotated[UploadFile, File(description="JPEG, PNG, or static WebP image")],
    min_score: MinScore = 0.5,
    classes: CensorClasses = None,
) -> Response:
    data = await file.read(get_settings().max_upload_bytes + 1)
    result = await _run_nudity_operation(
        partial(censor_image, data, min_score=min_score, classes=classes),
    )
    return Response(
        content=result.content,
        media_type=result.output_format.media_type,
        headers={
            "Content-Disposition": f'inline; filename="censored.{result.output_format.extension}"',
            "X-Image-Width": str(result.width),
            "X-Image-Height": str(result.height),
            "X-Censored-Count": str(result.count),
        },
    )
