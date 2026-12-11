import base64
import importlib
from io import BytesIO
from uuid import uuid4

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sonakit.app import app
from sonakit.capabilities.image_age_estimation import service
from sonakit.capabilities.image_age_estimation.models import InferenceMode
from sonakit.capabilities.image_age_estimation.provider import (
    AgeEstimate,
    PersonCandidate,
    PersonScan,
)
from sonakit.capabilities.image_age_estimation.remote import PublicResolver, validate_url
from sonakit.capabilities.image_age_estimation.sources import decode_source
from sonakit.core import resource_middleware
from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.core.resources import busy_error

ENDPOINT = "/api/v1/image/age/estimate"


def assert_error(response, status, code):
    assert response.status_code == status
    error = response.json()
    assert error["code"] == code
    assert isinstance(error["detail"], str) and error["detail"]
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert error["request_id"] == response.request.headers["X-Request-ID"]
    assert "people" not in error
    return error


@pytest.fixture
def photo():
    output = BytesIO()
    Image.new("RGB", (31, 48), "red").save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def adult_backend(monkeypatch):
    class Backend:
        def scan(self, rgb, **kwargs):
            assert rgb.shape == (48, 31, 3)
            return PersonScan([PersonCandidate((0, 0, 31, 48), None, 0.95, None)])

        def estimate_batch(self, rgb, people):
            return [AgeEstimate(34.0, InferenceMode.FACE_ONLY) for _ in people]

    monkeypatch.setattr(service, "_get_provider", Backend)


@pytest.fixture
def client(adult_backend):
    as_client = TestClient(app, headers={"X-Request-ID": str(uuid4())})
    try:
        yield as_client
    finally:
        as_client.close()


def test_normal_entrypoint_accepts_all_four_sources(client, photo, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")

    async def fetch(url, maximum, timeout):
        assert url.raw_host in {"example.org", "www.python.org"}
        assert len(photo) < maximum and timeout > 0
        return photo

    monkeypatch.setattr(router, "fetch_image", fetch)
    sources = [
        {"files": {"file": ("image.bin", photo, "application/octet-stream")}},
        {"content": photo, "headers": {"Content-Type": "application/octet-stream"}},
        {"content": photo, "headers": {"Content-Type": "image/png"}},
        {"json": {"source": {"type": "base64", "data": base64.b64encode(photo).decode()}}},
        {"json": {"source": {"type": "url", "url": "https://example.org/photo.png"}}},
        {"json": {"source": {"type": "url", "url": "https://www.python.org/photo.png"}}},
    ]
    responses = [client.post(ENDPOINT, **request) for request in sources]
    assert all(response.status_code == 200 for response in responses)
    assert all(response.json() == responses[0].json() for response in responses)
    assert responses[0].json() == {
        "people": [{"bounding_box": [0, 0, 1, 1], "estimated_age_years": 34.0}]
    }
    spec = client.get("/openapi.json").json()["paths"][ENDPOINT]["post"]
    assert set(spec["requestBody"]["content"]) >= {
        "image/heic",
        "image/png",
        "application/json",
        "application/octet-stream",
        "multipart/form-data",
    }
    assert set(spec["responses"]) >= {"400", "408", "413", "415", "502", "503", "504"}


@pytest.mark.parametrize(
    ("endpoint", "media_type", "chunks"),
    [
        (ENDPOINT, "application/octet-stream", [b"x" * 100, b"x"]),
        (ENDPOINT, "application/json", [b" " * 4232, b" "]),
        (
            "/api/v1/image/compress",
            "multipart/form-data; boundary=test",
            [
                b'--test\r\nContent-Disposition: form-data; name="file"; filename="x.png"\r\n\r\n',
                b"x" * 65_636,
            ],
        ),
    ],
)
def test_declared_and_streamed_limits_share_error_contract(
    monkeypatch, endpoint, media_type, chunks
):
    monkeypatch.setattr(get_settings(), "max_upload_bytes", 100)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://test",
            headers={"X-Request-ID": str(uuid4()), "Content-Type": media_type},
        ) as client:

            async def body():
                for chunk in chunks:
                    yield chunk

            async def unread():
                pytest.fail("Content-Length above the limit must be rejected before reading")
                yield b""

            declared = await client.post(
                endpoint,
                content=unread(),
                headers={"Content-Length": str(sum(len(chunk) for chunk in chunks))},
            )
            streamed = await client.post(endpoint, content=body())
            assert "content-length" not in streamed.request.headers
            assert assert_error(declared, 413, "image_too_large") == assert_error(
                streamed, 413, "image_too_large"
            )

    anyio.run(exercise)


@pytest.mark.parametrize(("idle", "deadline"), [(0.04, 3.0), (3.0, 0.04)])
def test_upload_idle_and_deadline_return_structured_408(monkeypatch, idle, deadline):
    monkeypatch.setattr(resource_middleware, "IO_IDLE_SECONDS", idle)
    monkeypatch.setattr(get_settings(), "image_request_timeout_seconds", deadline)

    async def exercise():
        async def slow_body():
            yield b"first chunk"
            await anyio.sleep_forever()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://test",
            headers={"X-Request-ID": str(uuid4()), "Content-Type": "application/octet-stream"},
        ) as client:
            assert_error(await client.post(ENDPOINT, content=slow_body()), 408, "upload_timeout")

    anyio.run(exercise)


@pytest.mark.parametrize("setting", ["max_image_pixels", "max_image_dimension"])
def test_image_probe_limit_uses_structured_413(client, photo, monkeypatch, setting):
    monkeypatch.setattr(get_settings(), setting, 40)
    response = client.post(ENDPOINT, content=photo, headers={"Content-Type": "image/png"})
    assert_error(response, 413, "image_too_large")


def test_unsupported_image_content_returns_structured_415(client):
    output = BytesIO()
    Image.new("RGB", (31, 48), "red").save(output, format="GIF")
    response = client.post(
        ENDPOINT, content=output.getvalue(), headers={"Content-Type": "image/png"}
    )
    assert_error(response, 415, "unsupported_image_format")


def test_base64_decoded_file_limit_returns_structured_413(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_upload_bytes", 1)
    response = client.post(ENDPOINT, json={"source": {"type": "base64", "data": "AAAA"}})
    assert_error(response, 413, "image_too_large")


def test_admission_rejection_returns_reason_and_retry_header(client, photo, monkeypatch):
    def reject():
        raise busy_error("queue_full")

    monkeypatch.setattr(resource_middleware, "get_scheduler", reject)
    response = client.post(ENDPOINT, content=photo, headers={"Content-Type": "image/png"})
    assert assert_error(response, 503, "resource_busy")["reason"] == "queue_full"
    assert response.headers["Retry-After"] == "1"


@pytest.mark.parametrize(
    ("budget_ms", "expected_deadline"),
    [(None, 102.0), ("250", 100.25), ("9000", 102.0)],
)
def test_caller_budget_caps_ingress_deadline(
    client, photo, monkeypatch, budget_ms, expected_deadline
):
    class Scheduler:
        def stage(self, kind, **kwargs):
            assert kind == "upload"
            assert kwargs["deadline"] == expected_deadline
            raise busy_error("queue_full")

    monkeypatch.setattr(get_settings(), "image_request_timeout_seconds", 2.0)
    monkeypatch.setattr(resource_middleware, "monotonic", lambda: 100.0)
    monkeypatch.setattr(resource_middleware, "get_scheduler", Scheduler)
    headers = {"Content-Type": "image/png"}
    if budget_ms is not None:
        headers["X-Request-Timeout-Ms"] = budget_ms
    response = client.post(ENDPOINT, content=photo, headers=headers)
    assert assert_error(response, 503, "resource_busy")["reason"] == "queue_full"


@pytest.mark.parametrize("values", [["0"], ["-1"], ["1.5"], ["1000000000"], ["100", "200"]])
def test_malformed_caller_budget_rejected_before_processing(client, photo, values):
    headers = [("Content-Type", "image/png"), ("X-Request-ID", str(uuid4()))]
    headers += [("X-Request-Timeout-Ms", value) for value in values]
    response = client.post(ENDPOINT, content=photo, headers=headers)
    assert_error(response, 400, "invalid_request_timeout")


def test_processing_deadline_returns_error_without_estimation_results(client, photo, monkeypatch):
    class IncompleteBackend:
        def scan(self, rgb, **kwargs):
            raise TimeoutError("deadline")

    monkeypatch.setattr(service, "_get_provider", IncompleteBackend)
    response = client.post(ENDPOINT, content=photo, headers={"Content-Type": "image/png"})
    error = assert_error(response, 504, "image_processing_timeout")
    assert "diagnostics" not in error
    assert "people" not in error


def test_invalid_source_does_not_echo_sensitive_payload(client):
    marker = "do-not-echo"
    response = client.post(
        ENDPOINT, json={"source": {"type": "base64", "data": marker, "url": marker}}
    )
    assert response.status_code == 400 and marker not in response.text
    response = client.post(
        ENDPOINT,
        content=b'{"source":{"type":"base64","type":"url","url":"https://example.org/a"}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400


def test_truncated_jpeg_returns_a_decode_reason_without_running_the_model(client, monkeypatch):
    output = BytesIO()
    Image.new("RGB", (64, 64), "red").save(output, format="JPEG")

    def unexpected_provider():
        pytest.fail("Truncated input must be rejected before inference")

    monkeypatch.setattr(service, "_get_provider", unexpected_provider)
    response = client.post(
        ENDPOINT, files={"file": ("photo.jpg", output.getvalue()[:-64], "image/jpeg")}
    )
    assert assert_error(response, 400, "invalid_image")["reason"] == "image_decode_failed"


@pytest.mark.parametrize("value", ["AA===", "a b=", "data:image/png;base64,AAAA", "e30"])
def test_invalid_base64(value):
    with pytest.raises(CapabilityError, match="standard padded Base64"):
        decode_source(f'{{"source":{{"type":"base64","data":"{value}"}}}}'.encode(), 1000)


def test_decoded_base64_has_its_own_size_limit():
    with pytest.raises(CapabilityError) as exc:
        decode_source(b'{"source":{"type":"base64","data":"AAAA"}}', 1)
    assert exc.value.status_code == 413


@pytest.mark.parametrize(
    "value",
    [
        "http://example.org/a",
        "https://example.org:444/a",
        "https://example.org/a#",
        "https://user@example.org/a",
        "https://127.0.0.1/img",
        "https://[::1]/img",
        "https://[::ffff:10.0.0.1]/img",
        "https://127.1/a",
        "https://224.0.0.1/a",
        "https://192.88.99.1/a",
        "https://192.0.0.9/a",
    ],
)
def test_url_validation_rejects_unsupported_destinations(value):
    with pytest.raises(CapabilityError) as exc:
        validate_url(value)
    assert exc.value.status_code == 400


def test_signed_url_preserves_path_and_query_encoding():
    signed = "https://EXAMPLE.org/path%2Fimage?key=Ab%2Fc%3D"
    url = validate_url(signed)
    assert url.raw_path_qs == "/path%2Fimage?key=Ab%2Fc%3D"
    international = validate_url("https://bücher.example/path%2Fimage?key=Ab%2Fc%3D")
    assert international.raw_host == "xn--bcher-kva.example"
    assert international.raw_path_qs == url.raw_path_qs


def test_resolver_checks_the_actual_address_records(monkeypatch):
    async def exercise():
        policy = PublicResolver()

        async def mixed(*args):
            return [{"host": "8.8.8.8"}, {"host": "169.254.169.254"}]

        async def public(*args):
            return [{"host": "8.8.8.8"}]

        try:
            monkeypatch.setattr(policy._resolver, "resolve", mixed)
            with pytest.raises(OSError, match="public addresses"):
                await policy.resolve("example.org")
            monkeypatch.setattr(policy._resolver, "resolve", public)
            assert await policy.resolve("example.org") == await public()
        finally:
            await policy.close()

    anyio.run(exercise)


@pytest.mark.parametrize(
    ("status", "headers", "oversize", "expected", "code"),
    [
        (200, {}, None, 200, None),
        (302, {"Location": "https://example.org/a"}, None, 502, "image_url_fetch_failed"),
        (200, {"Content-Encoding": "gzip"}, None, 502, "image_url_fetch_failed"),
        (200, {}, "declared", 413, "image_too_large"),
        (200, {}, "streamed", 413, "image_too_large"),
    ],
)
def test_remote_download_checks_response_and_stream(
    client, photo, monkeypatch, status, headers, oversize, expected, code
):
    from sonakit.capabilities.image_age_estimation import remote

    class Response:
        content_length = len(photo) + 1 if oversize == "declared" else None

        def __init__(self):
            self.status = status
            self.headers = headers
            self.content = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def iter_chunked(self, size):
            yield photo[: len(photo) // 2]
            yield photo[len(photo) // 2 :]
            if oversize == "streamed":
                yield b"x"

    class Session:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False
            assert kwargs["auto_decompress"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def get(self, url, *, allow_redirects):
            assert allow_redirects is False
            return Response()

    monkeypatch.setattr(get_settings(), "max_upload_bytes", len(photo))
    monkeypatch.setattr(remote.aiohttp, "ClientSession", Session)
    response = client.post(
        ENDPOINT, json={"source": {"type": "url", "url": "https://example.org/image.png"}}
    )
    if expected == 200:
        assert response.status_code == 200
        assert response.json()["people"][0]["estimated_age_years"] == 34.0
    else:
        assert_error(response, expected, code)


def test_download_capacity_timeout_and_recovery(adult_backend, monkeypatch, photo):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 1.3)

    async def exercise():
        fetching = anyio.Event()

        async def fetch(url, maximum, timeout):
            if url.path == "/hold":
                fetching.set()
                await anyio.sleep_forever()
            return photo

        monkeypatch.setattr(router, "fetch_image", fetch)
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://test",
                headers={"X-Request-ID": str(uuid4())},
            ) as transport,
            anyio.create_task_group() as tasks,
        ):

            async def send(path):
                return await transport.post(
                    ENDPOINT, json={"source": {"type": "url", "url": f"https://example.org/{path}"}}
                )

            async def slow():
                response = await send("hold")
                assert_error(response, 504, "image_url_timeout")

            tasks.start_soon(slow)
            with anyio.fail_after(1):
                await fetching.wait()
                raw = await transport.post(
                    ENDPOINT, content=photo, headers={"Content-Type": "image/png"}
                )
                assert raw.status_code == 200
            # Wait for the timeout and then verify the same download slot is usable.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://test",
            headers={"X-Request-ID": str(uuid4())},
        ) as transport:
            recovered = await transport.post(
                ENDPOINT, json={"source": {"type": "url", "url": "https://example.org/fast"}}
            )
            assert recovered.status_code == 200

    anyio.run(exercise)
