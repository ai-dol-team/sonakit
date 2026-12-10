import importlib
import socket
import threading
from io import BytesIO
from pathlib import Path
from time import monotonic

import anyio
import httpx
import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

from sonakit.capabilities.image_minor_detection import MODULE, service
from sonakit.capabilities.image_minor_detection.models import MinorDetectionReason
from sonakit.capabilities.image_minor_detection.provider import (
    ASSETS,
    MANIFEST,
    FaceCandidate,
    FaceScan,
    LocalAgeProvider,
    quality_reasons,
    validate_age_output,
    verify_models,
    verify_sources,
)
from sonakit.core.errors import CapabilityError
from sonakit.core.resource_middleware import ResourceMiddleware
from sonakit.core.resources import get_scheduler


def image_bytes():
    rgb = np.random.default_rng(0).integers(40, 210, (240, 320, 3), dtype=np.uint8)
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return output.getvalue()


def face(x=30, score=0.95):
    return FaceCandidate(
        (x, 30, 90, 110),
        score,
        np.array(
            [[x + 25, 60], [x + 65, 60], [x + 45, 85], [x + 30, 110], [x + 60, 110]], dtype=float
        ),
    )


class FakeProvider:
    def __init__(self, ages=(), reasons=()):
        self.ages = ages
        self.reasons = list(reasons)
        self.calls = 0

    def scan(self, rgb, **kwargs):
        return FaceScan([face(30 + index * 100) for index in range(len(self.ages))], self.reasons)

    def estimate(self, rgb, candidate):
        self.calls += 1
        return float(self.ages[(candidate.box[0] - 30) // 100])


@pytest.fixture
def provider(monkeypatch):
    runtime = FakeProvider([30])
    monkeypatch.setattr(service, "_get_provider", lambda: runtime)
    return runtime


@pytest.mark.parametrize(
    ("ages", "expected"),
    [
        ([30], False),
        ([17.99], True),
        ([18.00], False),
        ([18.01], False),
        ([30, 17.99], True),
        ([30, 18.00], False),
    ],
)
def test_binary_screening_through_application(provider, ages, expected):
    from sonakit.app import app

    provider.ages = ages
    client = TestClient(app, headers={"X-Request-ID": "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"})
    try:
        response = client.post(
            "/api/v1/image/minors/detect",
            content=image_bytes(),
            headers={"Content-Type": "image/png"},
        )
    finally:
        client.close()
    assert response.status_code == 200, response.json()
    result = response.json()
    assert result["has_suspected_minor"] is expected
    assert result["analysis_complete"] and result["face_count"] == len(ages)
    assert result["coverage"] == "detected_faces_only" and result["policy_calibrated"] is False
    assert "status" not in result and all("status" not in face for face in result["faces"])


@pytest.mark.parametrize(("first_age", "http_status"), [(17.99, 200), (18.0, 504)])
def test_partial_result_through_application(provider, monkeypatch, first_age, http_status):
    from sonakit.app import app

    provider.ages = [first_age, 30]
    elapsed = [0.0]
    monkeypatch.setattr(service, "monotonic", lambda: elapsed[0])
    estimate = provider.estimate

    def slow_second_estimate(rgb, candidate):
        age = estimate(rgb, candidate)
        if provider.calls == 2:
            elapsed[0] = 1000
        return age

    monkeypatch.setattr(provider, "estimate", slow_second_estimate)
    request_id = "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"
    client = TestClient(app, headers={"X-Request-ID": request_id})
    try:
        response = client.post(
            "/api/v1/image/minors/detect",
            content=image_bytes(),
            headers={"Content-Type": "image/png"},
        )
    finally:
        client.close()
    body = response.json()
    assert response.status_code == http_status, body
    if http_status == 200:
        assert body["has_suspected_minor"] is True
        diagnostics = body
    else:
        assert "has_suspected_minor" not in body
        assert body["code"] == "minor_detection_timeout" and body["request_id"] == request_id
        diagnostics = body["diagnostics"]
    assert diagnostics["analysis_complete"] is False
    assert "processing_budget_exceeded" in diagnostics["reasons"]
    assert diagnostics["faces"][1]["estimated_age"] is None


@pytest.mark.parametrize(
    "reason", [MinorDetectionReason.FACE_LIMIT, MinorDetectionReason.DETECTION_LIMIT]
)
def test_incomplete_analysis_preserves_only_suspected_evidence(provider, reason):
    provider.reasons = [reason]
    with pytest.raises(CapabilityError) as error:
        service.screen_image(image_bytes())
    assert error.value.status_code == 503
    assert error.value.reason == reason
    assert error.value.diagnostics["analysis_complete"] is False
    provider.ages = [10]
    result = service.screen_image(image_bytes())
    assert result.has_suspected_minor is True and not result.analysis_complete


def test_quality_failure_skips_age_inference(provider):
    output = BytesIO()
    Image.new("RGB", (320, 240), "white").save(output, format="PNG")
    with pytest.raises(CapabilityError) as error:
        service.screen_image(output.getvalue())
    assert error.value.code == "minor_detection_face_quality"
    failed_face = error.value.diagnostics["faces"][0]
    assert MinorDetectionReason.BLUR in failed_face["reasons"]
    assert MinorDetectionReason.LIGHT in failed_face["reasons"]
    assert failed_face["estimated_age"] is None
    assert provider.calls == 0


def test_quality_geometry_and_size_gates():
    rgb = np.asarray(Image.open(BytesIO(image_bytes())))
    small = FaceCandidate((30, 30, 20, 20), 0.9, face().landmarks, True)
    issues = quality_reasons(rgb, small)
    assert MinorDetectionReason.SMALL in issues
    assert MinorDetectionReason.CLIPPED in issues
    assert MinorDetectionReason.POSE in issues
    points = face().landmarks.copy()
    points[2, 0] += 30
    assert MinorDetectionReason.POSE in quality_reasons(rgb, FaceCandidate(face().box, 0.9, points))


def test_time_budget_errors_when_no_evidence_was_obtained(provider, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(service, "monotonic", lambda: clock[0])

    def slow_scan(*args, **kwargs):
        clock[0] = 1000
        return FaceScan([face()], [])

    monkeypatch.setattr(provider, "scan", slow_scan)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(image_bytes())
    assert error.value.status_code == 504
    assert not error.value.diagnostics["analysis_complete"]
    assert MinorDetectionReason.TIME_LIMIT in error.value.diagnostics["reasons"]
    assert provider.calls == 0


def test_backend_errors_are_503_not_empty_success(provider, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("private backend details")

    monkeypatch.setattr(provider, "estimate", fail)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(image_bytes())
    assert error.value.code == "age_inference_failed"
    assert error.value.status_code == 503
    assert "private" not in str(error.value)
    monkeypatch.setattr(service, "_get_provider", fail)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(image_bytes())
    assert error.value.code == "age_unavailable"


@pytest.mark.parametrize(
    "raw",
    [
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([30]),
        np.array([[-1]]),
        np.array([[123]]),
        np.array([[30, 31]]),
    ],
)
def test_invalid_model_outputs_are_rejected(raw):
    with pytest.raises(ValueError, match="MiVOLO v2"):
        validate_age_output(raw)


def test_pinned_sources_are_unmodified():
    verify_sources()


def test_official_preprocessing_uses_letterbox_rgb_and_missing_modality():
    from mivolo_v2.mivolo_image_processor import MiVOLOImageProcessor

    processor = MiVOLOImageProcessor()
    # BGR blue=30, green=90, red=180; 2:1 crop has 96px vertical padding.
    bgr = np.full((40, 80, 3), [30, 90, 180], dtype=np.uint8)
    pixels = processor(images=[bgr])["pixel_values"].numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    assert pixels.shape == (1, 3, 384, 384)
    assert pixels.dtype == np.float32
    np.testing.assert_allclose(
        pixels[0, :, 192, 192], ([180, 90, 30] / np.float64(255) - mean) / std
    )
    np.testing.assert_allclose(pixels[0, :, 0, 192], -mean / std)
    np.testing.assert_allclose(pixels[0, :, 95, 192], -mean / std)
    np.testing.assert_allclose(pixels[0, :, 96, 192], pixels[0, :, 192, 192])
    missing = processor(images=[None])["pixel_values"].numpy()
    np.testing.assert_allclose(missing[0, :, 192, 192], -mean / std)
    assert (missing == missing[:, :, :1, :1]).all()


def test_provider_passes_original_bgr_face_crop_without_alignment(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    rgb = np.full((240, 320, 3), [180, 90, 30], dtype=np.uint8)
    crops = []

    def infer(bgr):
        crops.append(bgr)
        return 30.0

    monkeypatch.setattr(runtime, "_infer", infer)
    assert runtime.estimate(rgb, face()) == 30
    assert crops[0].shape == (110, 90, 3)
    np.testing.assert_array_equal(crops[0][0, 0], [30, 90, 180])


def test_startup_rejects_missing_or_tampered_weights(tmp_path):
    with pytest.raises(RuntimeError, match="missing or invalid"):
        verify_models(tmp_path)
    name, spec = next(iter(MANIFEST["artifacts"].items()))
    (tmp_path / name).write_bytes(b"x" * spec["size"])
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        verify_models(tmp_path)


def test_overlapping_tiles_are_merged_and_budgets_are_visible(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    calls = []

    def detect(view):
        calls.append(view.shape)
        # Same face in the overview, left tile and right tile of a 1600-wide image.
        x = [640 * 0.64, 640, 64][len(calls) - 1]
        scale = 0.64 if len(calls) == 1 else 1
        row = np.zeros((1, 15), dtype=np.float32)
        row[0, :4] = [x, 100 * scale, 100 * scale, 100 * scale]
        row[0, 14] = 0.95
        return row, 0

    monkeypatch.setattr(runtime, "_detect_view", detect)
    rgb = np.zeros((512, 1600, 3), dtype=np.uint8)
    scan = runtime.scan(rgb, max_faces=32, max_tiles=16, deadline=monotonic() + 10)
    assert len(calls) == 3
    assert len(scan.faces) == 1
    assert scan.faces[0].box[0] in {639, 640}
    calls.clear()
    scan = runtime.scan(rgb, max_faces=32, max_tiles=1, deadline=monotonic() + 10)
    assert MinorDetectionReason.DETECTION_LIMIT in scan.reasons


def age_app():
    app = FastAPI()
    app.add_middleware(ResourceMiddleware, paths=frozenset({"/api/v1/image/minors/detect"}))
    app.include_router(MODULE.router, prefix=f"/api/v1{MODULE.prefix}")

    @app.exception_handler(CapabilityError)
    async def handle(_request: Request, exc: CapabilityError):
        return JSONResponse(status_code=exc.status_code, content={"code": exc.code})

    return app


def test_api_and_image_error_contract(provider):
    with TestClient(age_app()) as client:
        response = client.post(
            "/api/v1/image/minors/detect",
            files={"file": ("not-an-extension", image_bytes(), "application/octet-stream")},
        )
        assert response.status_code == 200
        assert response.json()["has_suspected_minor"] is False
        invalid = client.post(
            "/api/v1/image/minors/detect", files={"file": ("fake.png", b"invalid", "image/png")}
        )
        assert invalid.status_code == 400
        assert invalid.json()["code"] == "invalid_image"


def test_busy_inference_does_not_starve_other_capabilities(provider, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_minor_detection.router")
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 2.0)
    release = threading.Event()
    app = age_app()

    @app.get("/probe")
    async def probe():
        return await anyio.to_thread.run_sync(lambda: {"ok": True})

    async def exercise():
        started = anyio.Event()
        result = service.screen_image(image_bytes())

        def block(*args, **kwargs):
            anyio.from_thread.run_sync(started.set)
            assert release.wait(3)
            return result

        monkeypatch.setattr(router, "screen_image", block)
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:

                async def post():
                    response = await client.post(
                        "/api/v1/image/minors/detect", files={"file": ("x.png", image_bytes())}
                    )
                    assert response.status_code == 200

                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(post)
                    try:
                        with anyio.fail_after(1):
                            await started.wait()
                        with monkeypatch.context() as contention:
                            contention.setattr(
                                service._settings, "image_request_timeout_seconds", 0.3
                            )
                            busy = await client.post(
                                "/api/v1/image/minors/detect",
                                files={"file": ("x.png", image_bytes())},
                            )
                        assert busy.status_code == 503
                        assert busy.json()["code"] == "resource_busy"
                        body_read = False

                        async def invalid_body():
                            nonlocal body_read
                            body_read = True
                            yield b"invalid multipart data"

                        invalid = await client.post(
                            "/api/v1/image/minors/detect",
                            content=invalid_body(),
                            headers={"Content-Type": "multipart/form-data; boundary=test"},
                        )
                        assert invalid.status_code == 400
                        assert body_read is True
                        with anyio.fail_after(1):
                            assert (await client.get("/probe")).json() == {"ok": True}
                    finally:
                        release.set()
                await post()
        finally:
            release.set()
            limiter.total_tokens = previous

    anyio.run(exercise)


def test_slow_upload_does_not_block_inference_and_releases_upload_slot(provider, monkeypatch):
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 0.5)

    async def exercise():
        started = anyio.Event()
        timed_out = anyio.Event()
        payload = image_bytes()

        async def slow_body():
            started.set()
            await anyio.sleep_forever()
            yield b"not reached"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(age_app()), base_url="http://test"
        ) as client:

            async def upload():
                response = await client.post(
                    "/api/v1/image/minors/detect",
                    content=slow_body(),
                    headers={"Content-Type": "multipart/form-data; boundary=test"},
                )
                assert response.status_code == 408
                assert response.json()["code"] == "upload_timeout"
                timed_out.set()

            async with anyio.create_task_group() as tasks:
                tasks.start_soon(upload)
                await started.wait()
                fast = await client.post(
                    "/api/v1/image/minors/detect", files={"file": ("x.png", payload)}
                )
                assert fast.status_code == 200
                assert not timed_out.is_set()

            recovered = await client.post(
                "/api/v1/image/minors/detect", files={"file": ("x.png", payload)}
            )
            assert recovered.status_code == 200
            assert provider.calls == 2

    anyio.run(exercise)


def test_disconnected_queued_request_releases_its_buffer_without_inference(provider, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_minor_detection.router")
    payload = image_bytes()
    prefix = b'--photo\r\nContent-Disposition: form-data; name="file"; filename="test.png"\r\n\r\n'
    body = prefix + payload + b"\r\n--photo--\r\n"
    result = service.screen_image(payload)

    async def exercise():
        active = anyio.Event()
        release = anyio.Event()
        disconnected = anyio.Event()
        response_finished = anyio.Event()
        calls = []

        def detect(*args, **kwargs):
            calls.append(1)
            anyio.from_thread.run_sync(active.set)
            anyio.from_thread.run(release.wait)
            return result

        async def send_request(leave: anyio.Event, expected):
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await leave.wait()
                return {"type": "http.disconnect"}

            request = Request(
                {
                    "type": "http",
                    "headers": [(b"content-type", b"multipart/form-data; boundary=photo")],
                },
                receive,
            )
            response = await router.screen(request)
            if expected == 499:
                assert response.status_code == expected
                response_finished.set()
            else:
                assert response == result

        monkeypatch.setattr(router, "screen_image", detect)
        async with anyio.create_task_group() as tasks:
            with anyio.fail_after(3):
                tasks.start_soon(send_request, anyio.Event(), 200)
                try:
                    await active.wait()
                    scheduler = get_scheduler()
                    tasks.start_soon(send_request, disconnected, 499)
                    while not scheduler._waiting:
                        await anyio.sleep(0.01)
                    disconnected.set()
                    await response_finished.wait()
                    assert not scheduler._waiting
                    assert len(calls) == 1
                finally:
                    release.set()

    anyio.run(exercise)


@pytest.mark.skipif(
    not all((ASSETS / name).is_file() for name in MANIFEST["artifacts"]),
    reason="Run scripts/download_age_models.py to enable real offline inference tests",
)
def test_real_models_run_without_network(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("Runtime must never connect to the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    runtime = LocalAgeProvider(ASSETS)
    monkeypatch.setattr(service, "_get_provider", lambda: runtime)
    blank = BytesIO()
    Image.new("RGB", (256, 256), "gray").save(blank, format="PNG")
    with pytest.raises(CapabilityError) as error:
        service.screen_image(blank.getvalue())
    assert error.value.code == "minor_detection_no_face"
    assert error.value.diagnostics["face_count"] == 0
    # Exercise real face-crop preprocessing and MiVOLO output without network access.
    rgb = np.asarray(Image.open(BytesIO(image_bytes())))
    output = runtime.estimate(rgb, face())
    assert 0 <= output <= 122
    fixture = Path(__file__).parent / "fixtures/age/astronaut.png"
    result = service.screen_image(fixture.read_bytes())
    assert result.face_count == 1
    assert result.faces[0].estimated_age is not None
    with Image.open(fixture) as original:
        multiple = Image.new("RGB", (1600, 512), "gray")
        multiple.paste(original, (0, 0))
        multiple.paste(original, (1024, 0))
        output = BytesIO()
        multiple.save(output, format="PNG")
    multi = service.screen_image(output.getvalue())
    assert multi.face_count == 2
    assert multi.analysis_complete
    assert all(item.estimated_age is not None for item in multi.faces)


def test_exif_orientation_and_original_coordinates(provider):
    provider.ages = []
    output = BytesIO()
    original = Image.new("RGB", (40, 80), "gray")
    exif = Image.Exif()
    exif[274] = 6
    original.save(output, format="JPEG", exif=exif)
    with pytest.raises(CapabilityError) as error:
        service.screen_image(output.getvalue())
    assert (error.value.diagnostics["width"], error.value.diagnostics["height"]) == (80, 40)


def test_full_application_age_request_id_and_failure_contract(monkeypatch):
    from sonakit.app import app

    def unavailable():
        raise RuntimeError("missing weights")

    monkeypatch.setattr(service, "_get_provider", unavailable)
    # No context manager: isolate the request contract from other model startup checks.
    client = TestClient(app)
    try:
        missing_id = client.post(
            "/api/v1/image/minors/detect", files={"file": ("source.png", image_bytes())}
        )
        assert missing_id.status_code == 400
        request_id = "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"
        failed = client.post(
            "/api/v1/image/minors/detect",
            files={"file": ("source.png", image_bytes())},
            headers={"X-Request-ID": request_id},
        )
        assert failed.status_code == 503
        assert failed.json()["code"] == "age_unavailable"
        assert failed.json()["request_id"] == request_id
        assert failed.headers["x-request-id"] == request_id
    finally:
        client.close()
