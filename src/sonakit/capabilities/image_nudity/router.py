from __future__ import annotations

from functools import partial
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import Response

from sonakit.core.openapi import (
    IMAGE_BINARY_CONTENT,
    IMAGE_DIMENSION_HEADERS,
    IMAGE_ERROR_RESPONSES,
)
from sonakit.media.jobs import IMAGE_RESOURCE_RESPONSES, read_image_file, run_image_work

from .models import DetectionResponse, NudityClass
from .service import censor_image, detect_image

router = APIRouter()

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
    **IMAGE_RESOURCE_RESPONSES,
    503: {
        **IMAGE_RESOURCE_RESPONSES[503],
        "description": "Shared processing capacity or the model runtime is unavailable.",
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
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or static WebP image")],
    min_score: MinScore = 0.5,
    classes: DetectionClasses = None,
) -> DetectionResponse | Response:
    data = await read_image_file(request, file)
    return await run_image_work(
        request,
        data,
        partial(detect_image, min_score=min_score, classes=classes),
        kind="nudity_detect",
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
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or static WebP image")],
    min_score: MinScore = 0.5,
    classes: CensorClasses = None,
) -> Response:
    data = await read_image_file(request, file)
    result = await run_image_work(
        request,
        data,
        partial(censor_image, min_score=min_score, classes=classes),
        kind="nudity_censor",
    )
    if isinstance(result, Response):
        return result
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
