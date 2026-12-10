"""Bounded multipart image uploads parsed directly into memory."""

from __future__ import annotations

import re

from fastapi import Request
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.requests import ClientDisconnect

from sonakit.core.errors import CapabilityError, ImageTooLargeError

MULTIPART_OVERHEAD_BYTES = 64 * 1024
PART_HEADER_BYTES = 8 * 1024
_BOUNDARY = re.compile(rb"[0-9A-Za-z'()+_,./:=? -]{1,70}")
_HEADER_NAME = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def _invalid(detail: str) -> CapabilityError:
    return CapabilityError("invalid_upload", detail, 400)


class _ImagePart:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.data = bytearray()
        self.parts = 0
        self.ended = False
        self.part_finished = False
        self.file_headers = False
        self.header_bytes = 0
        self.in_headers = False
        self.headers: dict[bytes, bytes] = {}
        self.field = bytearray()
        self.value = bytearray()

    def part_begin(self) -> None:
        self.parts += 1
        if self.parts > 1:
            raise _invalid("Exactly one file form field is accepted.")
        self.in_headers = True

    def _header_fragment(self, destination: bytearray, data: bytes, start: int, end: int) -> None:
        destination.extend(memoryview(data)[start:end])

    def header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_fragment(self.field, data, start, end)

    def header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_fragment(self.value, data, start, end)

    def header_end(self) -> None:
        name = bytes(self.field).lower()
        if not _HEADER_NAME.fullmatch(name) or name in self.headers:
            raise _invalid("Multipart part headers are invalid or duplicated.")
        self.headers[name] = bytes(self.value)
        self.field.clear()
        self.value.clear()

    def headers_finished(self) -> None:
        disposition, options = parse_options_header(self.headers.get(b"content-disposition"))
        if disposition.lower() != b"form-data" or options.get(b"name") != b"file":
            raise _invalid("The only accepted form field is file.")
        if b"filename" not in options:
            raise _invalid("The file form field must include a filename parameter.")
        self.file_headers = True
        self.in_headers = False

    def part_data(self, data: bytes, start: int, end: int) -> None:
        if not self.file_headers:
            raise _invalid("File data arrived before valid multipart headers.")
        if len(self.data) + end - start > self.maximum:
            raise ImageTooLargeError("The uploaded image exceeds the file size limit.")
        self.data.extend(memoryview(data)[start:end])

    def part_end(self) -> None:
        if not self.file_headers:
            raise _invalid("The multipart file part is incomplete.")
        self.part_finished = True

    def end(self) -> None:
        self.ended = True


async def read_image_upload(request: Request, max_upload_bytes: int) -> bytes:
    """Read exactly one file part, without UploadFile, form parsing or temporary files."""
    content_types = request.headers.getlist("content-type")
    if len(content_types) > 1:
        raise _invalid("Only one Content-Type header is accepted.")
    content_type = content_types[0] if content_types else ""
    if len(content_type) > PART_HEADER_BYTES:
        raise ImageTooLargeError("The multipart Content-Type header is too large.")
    media_type, options = parse_options_header(content_type)
    if media_type.lower() != b"multipart/form-data":
        raise CapabilityError("unsupported_upload_type", "Use multipart/form-data.", 415)
    boundary = options.get(b"boundary", b"")
    if not _BOUNDARY.fullmatch(boundary) or boundary.endswith(b" "):
        raise _invalid("The multipart boundary is missing or invalid.")

    maximum_body = max_upload_bytes + MULTIPART_OVERHEAD_BYTES
    lengths = request.headers.getlist("content-length")
    expected_length = None
    if lengths:
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            raise _invalid("The Content-Length header is invalid.")
        # Compare decimal strings first to avoid huge attacker-controlled integers.
        normalized = lengths[0].lstrip("0") or "0"
        limit = str(maximum_body)
        if len(normalized) > len(limit) or (len(normalized) == len(limit) and normalized > limit):
            raise ImageTooLargeError("The multipart request exceeds the body size limit.")
        expected_length = int(normalized)

    part = _ImagePart(max_upload_bytes)
    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": part.part_begin,
            "on_header_field": part.header_field,
            "on_header_value": part.header_value,
            "on_header_end": part.header_end,
            "on_headers_finished": part.headers_finished,
            "on_part_data": part.part_data,
            "on_part_end": part.part_end,
            "on_end": part.end,
        },
        max_header_size=PART_HEADER_BYTES + 1,
        max_header_count=PART_HEADER_BYTES,
    )
    total = 0
    prefix = b"--" + boundary
    prefix_seen = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > maximum_body:
                raise ImageTooLargeError("The multipart request exceeds the body size limit.")
            # Only the first boundary and at most 8 KiB of headers use bytewise
            # feeding. It counts whitespace omitted by header callbacks without
            # reading parser internals. File bytes are processed in large chunks.
            offset = 0
            while offset < len(chunk) and not part.file_headers and not part.ended:
                if prefix_seen < len(prefix):
                    if chunk[offset] != prefix[prefix_seen]:
                        raise _invalid("The request must begin with its multipart boundary.")
                    prefix_seen += 1
                if part.in_headers:
                    part.header_bytes += 1
                    if part.header_bytes > PART_HEADER_BYTES:
                        raise ImageTooLargeError("Multipart part headers exceed the 8 KiB limit.")
                parser.write(chunk[offset : offset + 1])
                offset += 1
            if offset < len(chunk):
                parser.write(chunk[offset:])
        parser.finalize()
    except (MultipartParseError, ClientDisconnect, ValueError):
        raise _invalid("The multipart request is malformed or incomplete.") from None

    if expected_length is not None and total != expected_length:
        raise _invalid("The multipart request length does not match Content-Length.")
    # MultipartParser.finalize() does not validate completion; require the end callback.
    if not part.ended:
        raise _invalid("The multipart request is missing its closing boundary.")
    if not part.parts:
        raise CapabilityError("missing_file", "The file form field is required.", 422)
    if not part.part_finished or not part.file_headers:
        raise _invalid("The multipart file part is incomplete.")
    return bytes(part.data)
