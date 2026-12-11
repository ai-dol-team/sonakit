import threading
from functools import partial
from time import monotonic

from anyio import fail_after
from fastapi import APIRouter, Request, Response

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.openapi import IMAGE_ERROR_RESPONSES, ErrorResponse
from sonakit.core.resources import get_scheduler, request_deadline, run_until_disconnect, run_work
from sonakit.media.images import AGE_PHOTO_FORMATS, prepare_image

from .models import ImageAgeEstimationResponse
from .provider import AGE_BATCH_SIZE, AgeEstimate, age_batch_memory
from .remote import fetch_image, validate_url
from .service import (
    age_response,
    batch_duration_hint,
    detection_duration_hint,
    estimate_age_batch,
    finish_age_analysis,
    prepare_age_image,
)
from .sources import RAW_MEDIA_TYPES, Base64Source, URLSource, read_source

router = APIRouter()


@router.post(
    "/estimate",
    response_model=ImageAgeEstimationResponse,
    operation_id="estimate_image_ages",
    summary="Estimate ages in an image",
    description=(
        "Submit one static JPEG, PNG, WebP or supported HEIC/HEIF photo as a file, "
        "binary body, or JSON Base64/HTTPS source. Returns each detected person's "
        "normalized bounding box and estimated age in years. Age is null when it "
        "could not be estimated. An empty people array means no people were detected."
    ),
    responses={
        **IMAGE_ERROR_RESPONSES,
        200: {
            "description": ("Detected people with normalized bounds and estimated ages."),
        },
        400: {
            "model": ErrorResponse,
            "description": "Invalid image source, forbidden URL, or invalid photo.",
        },
        408: {
            "model": ErrorResponse,
            "description": "Image upload exceeded its idle limit or request deadline.",
        },
        413: {"model": ErrorResponse, "description": "Photo exceeds upload or decoder limits."},
        415: {"model": ErrorResponse, "description": "Unsupported photo format or encoding."},
        502: {"model": ErrorResponse, "description": "Could not download a remote image."},
        422: {
            "model": ErrorResponse,
            "description": "Invalid source parameters or too many people to process.",
        },
        500: {"model": ErrorResponse, "description": "Age estimation failed."},
        503: {
            "model": ErrorResponse,
            "description": "Resources or age estimation are temporarily unavailable.",
            "headers": {
                "Retry-After": {
                    "description": "Wait before retrying a transient busy response.",
                    "schema": {"type": "integer"},
                },
            },
        },
        504: {
            "model": ErrorResponse,
            "description": "The remote download or image processing deadline expired.",
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                **{
                    media: {"schema": {"type": "string", "format": "binary"}}
                    for media in sorted(RAW_MEDIA_TYPES)
                },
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
async def estimate(request: Request) -> ImageAgeEstimationResponse | Response:
    settings = get_settings()
    deadline = request_deadline(request)
    source = await read_source(request, settings.max_upload_bytes)
    cancellation_event = threading.Event()

    async def process() -> ImageAgeEstimationResponse:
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
                return await _estimate_source(request, data, deadline, cancellation_event)
        input_lease = request.scope.get("state", {}).get("resource_input_lease")
        if input_lease is not None:
            input_lease.reduce(memory=len(source), disk=0, fds=0)
            input_lease.account_buffer(len(source))
        return await _estimate_source(request, source, deadline, cancellation_event)

    return await run_until_disconnect(request, process, on_disconnect=cancellation_event.set)


async def _estimate_source(
    request: Request, data: bytes, deadline: float, cancellation_event: threading.Event
) -> ImageAgeEstimationResponse:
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
        image = await run_work(
            request,
            partial(
                prepare_age_image,
                prepared,
                deadline=deadline,
                cancellation_event=cancellation_event,
            ),
            kind="image_age_detection",
            memory=memory,
            deadline=deadline,
            duration_hint=detection_duration_hint(prepared),
            retain_memory=lambda image: image.rgb.nbytes,
        )
        estimates: list[AgeEstimate | None] = [None] * len(image.persons)
        offset = 0
        scheduler = get_scheduler()
        while offset < len(image.eligible_indices):
            scheduler.refresh(monotonic())
            crop_memory = 3 * image.rgb.nbytes
            available_workspace = max(0, scheduler.available_memory - crop_memory)
            batch_size = max(1, min(AGE_BATCH_SIZE, available_workspace // age_batch_memory(1)))
            indices = image.eligible_indices[offset : offset + batch_size]
            batch = await run_work(
                request,
                partial(
                    estimate_age_batch,
                    image,
                    indices,
                    deadline=deadline,
                    cancellation_event=cancellation_event,
                ),
                kind="image_age_batch",
                memory=age_batch_memory(len(indices)) + crop_memory,
                deadline=deadline,
                duration_hint=batch_duration_hint(len(indices)),
                remaining_duration_hint=batch_duration_hint(
                    len(image.eligible_indices) - offset - len(indices)
                ),
                retain_output=False,
            )
            for index, estimate in zip(indices, batch, strict=True):
                estimates[index] = estimate
            offset += len(indices)
        result = age_response(finish_age_analysis(image, estimates))
        if monotonic() >= deadline:
            raise CapabilityError(
                "image_processing_timeout", "Image processing exceeded the request deadline.", 504
            )
        return result
    finally:
        prepared.close()
