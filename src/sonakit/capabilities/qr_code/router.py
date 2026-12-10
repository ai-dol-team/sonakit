from __future__ import annotations

from functools import partial
from typing import Annotated

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import Response

from sonakit.capabilities.qr_code.models import (
    GenerateQrCodeRequest,
    RecognizeQrCodeResponse,
)
from sonakit.capabilities.qr_code.service import generate_qr_code, recognize_qr_codes
from sonakit.core.openapi import IMAGE_DIMENSION_HEADERS, IMAGE_ERROR_RESPONSES, ErrorResponse
from sonakit.core.resources import run_until_disconnect, run_work
from sonakit.media.jobs import IMAGE_RESOURCE_RESPONSES, read_image_file, run_image_work

router = APIRouter()


@router.post(
    "/generate",
    response_class=Response,
    description="Generate a PNG QR code from request-specific Unicode text.",
    responses={
        200: {
            "description": "Generated QR code PNG.",
            "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
            "headers": IMAGE_DIMENSION_HEADERS,
        },
        400: {"model": ErrorResponse, "description": "Text does not fit a QR code."},
        422: {"model": ErrorResponse, "description": "JSON parameters failed validation."},
        **IMAGE_RESOURCE_RESPONSES,
    },
    summary="Generate a QR code",
)
async def generate(request: Request, options: GenerateQrCodeRequest) -> Response:
    # QR version 40 has 177 modules per side, excluding the configured border.
    side = (177 + 2 * options.border) * options.box_size
    result = await run_until_disconnect(
        request,
        partial(
            run_work,
            request,
            partial(generate_qr_code, options),
            kind="qr_generate",
            memory=96 * 1024**2 + 16 * side**2,
            require_on_time=True,
        ),
    )
    if isinstance(result, Response):
        return result
    return Response(
        content=result.content,
        media_type="image/png",
        headers={
            "Content-Disposition": 'inline; filename="qrcode.png"',
            "X-Image-Width": str(result.width),
            "X-Image-Height": str(result.height),
        },
    )


@router.post(
    "/recognize",
    response_model=RecognizeQrCodeResponse,
    summary="Recognize QR codes in an image",
    description="Recognize one or more QR codes and return decoded text with corner coordinates.",
    responses={**IMAGE_ERROR_RESPONSES, **IMAGE_RESOURCE_RESPONSES},
)
async def recognize(
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or static WebP image")],
) -> RecognizeQrCodeResponse | Response:
    data = await read_image_file(request, file)
    codes = await run_image_work(request, data, recognize_qr_codes, kind="qr_recognize")
    if isinstance(codes, Response):
        return codes
    return RecognizeQrCodeResponse(count=len(codes), codes=codes)
