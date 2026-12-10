"""Decode one encoded photo from a minor screening request."""

from __future__ import annotations

import base64
import binascii
import json
from typing import Annotated, Literal

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sonakit.core.errors import CapabilityError, ImageTooLargeError
from sonakit.core.request_body import IMAGE_SOURCE_JSON_OVERHEAD_BYTES, base64_data_limit
from sonakit.core.resources import run_work
from sonakit.media.images import AGE_PHOTO_FORMATS

from .upload import read_bounded_body, read_image_upload, request_media_type

RAW_MEDIA_TYPES = frozenset(
    {"application/octet-stream", "image/heic", *(item.media_type for item in AGE_PHOTO_FORMATS)}
)


class Base64Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["base64"]
    data: Annotated[str, Field(min_length=1, json_schema_extra={"contentEncoding": "base64"})]


class URLSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["url"]
    url: Annotated[
        str,
        Field(
            min_length=1,
            max_length=2048,
            description="Direct HTTPS 443 URL on any public domain or public IP address.",
            json_schema_extra={"format": "uri"},
        ),
    ]


class ImageSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Annotated[Base64Source | URLSource, Field(discriminator="type")]


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON member")
        result[key] = value
    return result


def decode_source(body: bytes, maximum: int) -> bytes | URLSource:
    try:
        source = ImageSource.model_validate(
            json.loads(body.decode("utf-8"), object_pairs_hook=_unique_keys)
        ).source
    except (ValueError, RecursionError, ValidationError):
        raise CapabilityError(
            "invalid_image_source", "Provide exactly one typed image source.", 400
        ) from None
    if isinstance(source, URLSource):
        return source
    encoded = source.data
    if len(encoded) > base64_data_limit(maximum):
        raise ImageTooLargeError("The decoded image exceeds the file size limit.")
    try:
        if len(encoded) % 4:
            raise ValueError("Base64 padding required")
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise CapabilityError(
            "invalid_image_source", "Use standard padded Base64 for the data field.", 400
        ) from None
    if len(data) > maximum:
        raise ImageTooLargeError("The decoded image exceeds the file size limit.")
    return data


async def read_source(request: Request, maximum: int) -> bytes | URLSource:
    media_type, options = request_media_type(request)
    if media_type == b"multipart/form-data":
        return await read_image_upload(request, maximum, boundary=options.get(b"boundary", b""))
    if media_type.decode("latin1") in RAW_MEDIA_TYPES:
        return await read_bounded_body(request, maximum)
    if media_type == b"application/json":
        body = await read_bounded_body(
            request, base64_data_limit(maximum) + IMAGE_SOURCE_JSON_OVERHEAD_BYTES
        )
        return await run_work(
            request,
            lambda: decode_source(body, maximum),
            kind="image_source",
            memory=2 * len(body),
            retain_output=False,
        )
    raise CapabilityError(
        "unsupported_upload_type", "Use multipart, an image body, or an image source JSON.", 415
    )
