from __future__ import annotations

import tempfile

import anyio
import pytest
from starlette.requests import Request

from sonakit.capabilities.image_minor_detection.upload import (
    PART_HEADER_BYTES,
    read_image_upload,
)
from sonakit.core.errors import CapabilityError
from sonakit.core.request_body import MULTIPART_OVERHEAD_BYTES

BOUNDARY = b"Sonakit-test-boundary"
FILE_HEADER = b'Content-Disposition: form-data; name="file"; filename="image.png"'


def multipart(parts: list[tuple[bytes, bytes]], *, boundary: bytes = BOUNDARY) -> bytes:
    data = bytearray()
    for headers, content in parts:
        data.extend(b"--" + boundary + b"\r\n" + headers + b"\r\n\r\n" + content + b"\r\n")
    data.extend(b"--" + boundary + b"--\r\n")
    return bytes(data)


def request_for(
    body: bytes,
    *,
    chunk_size: int = 1024,
    content_type: bytes | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[Request, dict[str, int]]:
    headers = [(b"content-type", content_type or b"multipart/form-data; boundary=" + BOUNDARY)]
    headers.extend(extra_headers or [])
    cursor = 0
    calls = {"receive": 0}

    async def receive():
        nonlocal cursor
        calls["receive"] += 1
        chunk = body[cursor : cursor + chunk_size]
        cursor += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": cursor < len(body)}

    return Request(
        {"type": "http", "method": "POST", "path": "/", "headers": headers}, receive
    ), calls


def read(body: bytes, *, maximum: int = 1024, **kwargs) -> bytes:
    request, _ = request_for(body, **kwargs)
    return anyio.run(read_image_upload, request, maximum)


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 1024, 65536])
def test_streamed_upload_preserves_exact_binary_bytes(chunk_size):
    payload = bytes(range(256)) + b"\r\n--Sonakit-test-boundarX\r\n" + b"\x00\xff"
    body = multipart([(FILE_HEADER + b"\r\nContent-Type: image/png", payload)])
    assert read(body, chunk_size=chunk_size) == payload


def test_no_form_parser_or_temporary_files_are_used(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Image upload parsing must not use temporary files or Request.form")

    for name in ("SpooledTemporaryFile", "TemporaryFile", "NamedTemporaryFile"):
        monkeypatch.setattr(tempfile, name, fail)
    monkeypatch.setattr(Request, "form", fail)
    body = multipart([(FILE_HEADER, b"x" * (1024 * 1024 + 1))])
    assert read(body, maximum=2 * 1024 * 1024) == b"x" * (1024 * 1024 + 1)


def test_empty_valid_multipart_has_missing_file_422():
    with pytest.raises(CapabilityError) as error:
        read(multipart([]))
    assert (error.value.code, error.value.status_code) == ("missing_file", 422)


@pytest.mark.parametrize(
    "parts",
    [
        [(FILE_HEADER, b"a"), (FILE_HEADER, b"b")],
        [(FILE_HEADER, b"a"), (b'Content-Disposition: form-data; name="other"', b"b")],
        [(b'Content-Disposition: form-data; name="other"; filename="x"', b"a")],
        [(b"Content-Type: image/png", b"a")],
        [(FILE_HEADER + b"\r\n" + FILE_HEADER, b"a")],
    ],
)
def test_invalid_or_multiple_form_parts_are_rejected(parts):
    with pytest.raises(CapabilityError) as error:
        read(multipart(parts))
    assert (error.value.code, error.value.status_code) == ("invalid_upload", 400)


def test_file_part_does_not_require_a_filename():
    assert read(multipart([(b'Content-Disposition: form-data; name="file"', b"a")])) == b"a"


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not multipart",
        b"preamble\r\n" + multipart([(FILE_HEADER, b"a")]),
        b"--" + BOUNDARY + b"\r\nContent-Disposition: form-data; name=file",
        b"--" + BOUNDARY + b"\r\n" + FILE_HEADER + b"\r\n\r\na",
        b"--" + BOUNDARY + b"\r\n" + FILE_HEADER + b"\r\n\r\na\r\n--" + BOUNDARY + b"-",
    ],
)
def test_malformed_or_truncated_body_never_succeeds(body):
    with pytest.raises(CapabilityError) as error:
        read(body, chunk_size=3)
    assert (error.value.code, error.value.status_code) == ("invalid_upload", 400)


def test_file_size_limit_is_exact():
    assert read(multipart([(FILE_HEADER, b"x" * 100)]), maximum=100) == b"x" * 100
    with pytest.raises(CapabilityError) as error:
        read(multipart([(FILE_HEADER, b"x" * 101)]), maximum=100, chunk_size=9)
    assert error.value.status_code == 413


def test_whole_body_limit_includes_epilogue():
    body = multipart([(FILE_HEADER, b"a")]) + b"x" * MULTIPART_OVERHEAD_BYTES
    with pytest.raises(CapabilityError) as error:
        read(body, maximum=1, chunk_size=1024)
    assert error.value.status_code == 413


@pytest.mark.parametrize(
    "oversized_headers",
    [
        FILE_HEADER + b"\r\nX-Padding: " + b"x" * PART_HEADER_BYTES,
        FILE_HEADER + b"\r\nX-Padding:" + b" " * PART_HEADER_BYTES + b"x",
        FILE_HEADER
        + b"\r\n"
        + b"\r\n".join(b"X-" + str(i).encode() + b": " + b"x" * 100 for i in range(90)),
    ],
)
def test_raw_part_header_limit_includes_ignored_whitespace(oversized_headers):
    with pytest.raises(CapabilityError) as error:
        read(multipart([(oversized_headers, b"x")]), maximum=20000, chunk_size=17)
    assert error.value.status_code == 413


def test_exact_raw_header_limit_is_accepted():
    prefix = FILE_HEADER + b"\r\nX-Padding: "
    # The parser also counts the terminating header CRLF and empty-line CRLF.
    header = prefix + b"x" * (PART_HEADER_BYTES - len(prefix) - 4)
    assert read(multipart([(header, b"x")]), maximum=20000, chunk_size=13) == b"x"


@pytest.mark.parametrize("content_type", [b"image/png", b"application/json", b"text/plain"])
def test_non_multipart_media_is_415(content_type):
    with pytest.raises(CapabilityError) as error:
        read(b"x", content_type=content_type)
    assert error.value.status_code == 415


@pytest.mark.parametrize("boundary", [b"", b"x" * 71, b"bad\tvalue", b"has trailing space "])
def test_missing_or_invalid_boundary_is_400(boundary):
    with pytest.raises(CapabilityError) as error:
        read(b"x", content_type=b'multipart/form-data; boundary="' + boundary + b'"')
    assert error.value.status_code == 400


def test_quoted_boundary_and_case_insensitive_header_names():
    header = FILE_HEADER.lower()
    assert (
        read(
            multipart([(header, b"data")]),
            content_type=b'Multipart/Form-Data; Boundary="' + BOUNDARY + b'"',
        )
        == b"data"
    )


def test_declared_oversized_body_is_rejected_before_streaming():
    request, calls = request_for(b"x", extra_headers=[(b"content-length", b"9" * 5000)])
    with pytest.raises(CapabilityError) as error:
        anyio.run(read_image_upload, request, 1024)
    assert error.value.status_code == 413
    assert calls["receive"] == 0


def test_declared_length_must_match_actual_body():
    body = multipart([(FILE_HEADER, b"a")])
    with pytest.raises(CapabilityError) as error:
        read(body, extra_headers=[(b"content-length", str(len(body) + 1).encode())])
    assert error.value.status_code == 400


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-length", b"-1")],
        [(b"content-length", b"1"), (b"content-length", b"1")],
        [(b"content-type", b"multipart/form-data; boundary=other")],
    ],
)
def test_ambiguous_or_invalid_transport_headers_are_rejected(headers):
    with pytest.raises(CapabilityError) as error:
        read(multipart([(FILE_HEADER, b"a")]), extra_headers=headers)
    assert error.value.status_code == 400


def test_disconnected_upload_is_not_a_success():
    async def receive():
        return {"type": "http.disconnect"}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [(b"content-type", b"multipart/form-data; boundary=" + BOUNDARY)],
        },
        receive,
    )
    with pytest.raises(CapabilityError) as error:
        anyio.run(read_image_upload, request, 1024)
    assert error.value.status_code == 400
