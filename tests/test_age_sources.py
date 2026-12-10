import base64
import importlib
from io import BytesIO
from uuid import uuid4

import anyio
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sonakit.app import app
from sonakit.capabilities.image_minor_screening import service
from sonakit.capabilities.image_minor_screening.provider import FaceScan
from sonakit.capabilities.image_minor_screening.remote import PublicResolver, validate_url
from sonakit.capabilities.image_minor_screening.sources import decode_source
from sonakit.core.errors import CapabilityError

ENDPOINT = "/api/v1/image/minor/screen"


@pytest.fixture
def photo():
    output = BytesIO()
    Image.new("RGB", (31, 48), "red").save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def client(monkeypatch):
    class Backend:
        def scan(self, rgb, **kwargs):
            assert rgb.shape == (48, 31, 3)
            return FaceScan([], [])

    monkeypatch.setattr(service, "_get_provider", Backend)
    as_client = TestClient(app, headers={"X-Request-ID": str(uuid4())})
    try:
        yield as_client
    finally:
        as_client.close()


def test_normal_entrypoint_accepts_all_four_sources(client, photo, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_minor_screening.router")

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
    spec = client.get("/openapi.json").json()["paths"][ENDPOINT]["post"]
    assert set(spec["requestBody"]["content"]) >= {
        "image/heic",
        "image/png",
        "application/json",
        "application/octet-stream",
        "multipart/form-data",
    }
    assert set(spec["responses"]) >= {"400", "413", "415", "502", "503", "504"}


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
    ("status", "headers", "length", "chunks", "expected"),
    [
        (200, {}, None, [b"ab", b"cd"], 200),
        (302, {"Location": "https://example.org/a"}, None, [], 502),
        (200, {"Content-Encoding": "gzip"}, None, [], 502),
        (200, {}, 5, [], 413),
        (200, {}, None, [b"abcd", b"e"], 413),
    ],
)
def test_remote_download_checks_response_and_stream(
    monkeypatch, status, headers, length, chunks, expected
):
    from sonakit.capabilities.image_minor_screening import remote

    class Response:
        content_length = length

        def __init__(self):
            self.status = status
            self.headers = headers
            self.content = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def iter_chunked(self, size):
            for chunk in chunks:
                yield chunk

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

    async def exercise():
        monkeypatch.setattr(remote.aiohttp, "ClientSession", Session)
        url = validate_url("https://example.org/image.png")
        if expected == 200:
            assert await remote.fetch_image(url, 4, 0.1) == b"abcd"
        else:
            with pytest.raises(CapabilityError) as exc:
                await remote.fetch_image(url, 4, 0.1)
            assert exc.value.status_code == expected

    anyio.run(exercise)


def test_download_capacity_timeout_and_recovery(monkeypatch, photo):
    import httpx

    router = importlib.import_module("sonakit.capabilities.image_minor_screening.router")
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 0.4)

    class Backend:
        def scan(self, rgb, **kwargs):
            return FaceScan([], [])

    monkeypatch.setattr(service, "_get_provider", Backend)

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
                assert response.status_code == 504
                assert response.json()["code"] == "image_url_timeout"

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
