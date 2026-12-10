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
from sonakit.capabilities.image_minor_detection.models import AgePolicy, MinorDetectionReason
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
    return FaceCandidate((x, 30, 90, 110), score)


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
    assert result["decision"] == ("minor_suspected" if expected else "no_minor_detected")
    assert result["analysis_complete"] and result["face_count"] == len(ages)
    assert (
        result["coverage"] == "detected_faces_and_persons" and result["policy_calibrated"] is False
    )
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
        assert body["decision"] == "minor_suspected"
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
    result = service.screen_image(image_bytes())
    assert result.decision == "inconclusive"
    assert reason in result.reasons
    assert not result.analysis_complete
    provider.ages = [10]
    result = service.screen_image(image_bytes())
    assert result.decision == "minor_suspected" and not result.analysis_complete


def test_quality_failure_skips_age_inference(provider):
    output = BytesIO()
    Image.new("RGB", (320, 240), "white").save(output, format="PNG")
    result = service.screen_image(output.getvalue())
    assert result.decision == "inconclusive"
    assert MinorDetectionReason.BLUR in result.faces[0].reasons
    assert MinorDetectionReason.LIGHT in result.faces[0].reasons
    assert result.faces[0].estimated_age is None
    assert provider.calls == 0


def test_quality_uses_crop_size_and_pixels():
    rgb = np.asarray(Image.open(BytesIO(image_bytes())))
    small = FaceCandidate((30, 30, 20, 20), 0.9)
    assert quality_reasons(rgb, small) == [MinorDetectionReason.SMALL]
    assert quality_reasons(rgb, face()) == []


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


def test_provider_passes_paired_original_bgr_crops(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    rgb = np.full((150, 160, 3), [100, 110, 120], dtype=np.uint8)
    seen = []

    def infer(face_crop, body_crop):
        seen.append((face_crop.copy(), body_crop.copy()))
        return 23.0

    monkeypatch.setattr(runtime, "_infer", infer)
    candidate = FaceCandidate(
        (30, 30, 90, 100), 0.9, (10, 10, 130, 130), (((30, 30, 90, 100), False),)
    )
    assert runtime.estimate(rgb, candidate) == 23.0
    np.testing.assert_array_equal(seen[0][0], rgb[30:130, 30:120, ::-1])
    assert seen[0][1].shape == (130, 130, 3)
    assert not seen[0][1][20:120, 20:110].any()
    np.testing.assert_array_equal(seen[0][1][0, 0], [120, 110, 100])


def test_startup_rejects_missing_or_tampered_weights(tmp_path):
    with pytest.raises(RuntimeError, match="missing or invalid"):
        verify_models(tmp_path)
    name, spec = next(iter(MANIFEST["artifacts"].items()))
    (tmp_path / name).write_bytes(b"x" * spec["size"])
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        verify_models(tmp_path)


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
        assert response.json()["decision"] == "no_minor_detected"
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
    router_module = importlib.import_module("sonakit.capabilities.image_minor_detection.router")
    monkeypatch.setattr(router_module, "screening_duration_hint", lambda _: 0.01)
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
    empty = service.screen_image(blank.getvalue())
    assert empty.decision == "inconclusive" and empty.face_count == 0
    assert empty.reasons == [MinorDetectionReason.NO_ASSESSABLE_FACE]
    # Exercise real face-crop preprocessing and MiVOLO output without network access.
    rgb = np.asarray(Image.open(BytesIO(image_bytes())))
    output = runtime._infer(rgb[30:140, 30:120].copy(), None)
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
    result = service.screen_image(output.getvalue())
    assert (result.width, result.height) == (80, 40)
    assert result.decision == "inconclusive"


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


@pytest.mark.parametrize(
    ("age", "decision"),
    [
        (15.999, "minor_suspected"),
        (16, "inconclusive"),
        (18, "inconclusive"),
        (19.999, "inconclusive"),
        (20, "no_minor_detected"),
    ],
)
def test_configured_evidence_band_preserves_boundary_uncertainty(provider, age, decision):
    provider.ages = [age]
    policy = AgePolicy(suspected_below=16, adult_from=20)
    result = service.screen_image(image_bytes(), policy=policy)
    assert result.decision == decision
    assert result.analysis_complete
    assert result.faces[0].estimated_age == age
    assert result.suspected_below == 16 and result.adult_from == 20
    assert (MinorDetectionReason.AGE_UNCERTAIN in result.reasons) == (decision == "inconclusive")
    assert "has_suspected_minor" not in result.model_dump()


@pytest.mark.parametrize(("age", "decision"), [(30, "inconclusive"), (10, "minor_suspected")])
def test_unassessable_trusted_face_has_explicit_image_result(provider, monkeypatch, age, decision):
    provider.ages = [age, 30]
    real_quality = service.quality_reasons
    monkeypatch.setattr(
        service,
        "quality_reasons",
        lambda rgb, candidate, policy: (
            [MinorDetectionReason.BLUR]
            if candidate.box[0] == 130
            else real_quality(rgb, candidate, policy)
        ),
    )
    result = service.screen_image(image_bytes())
    assert result.decision == decision
    assert not result.analysis_complete
    assert result.faces[1].estimated_age is None
    assert provider.calls == 1


def test_deployed_policy_is_validated_and_fingerprinted(provider, monkeypatch, tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"suspected_below":16,"adult_from":20}')
    monkeypatch.setattr(service._settings, "minor_detection_policy_path", str(path))
    service.runtime_policy.cache_clear()
    try:
        provider.ages = [17]
        result = service.screen_image(image_bytes())
        assert result.decision == "inconclusive" and result.suspected_below == 16
        default = service.screen_image(image_bytes(), policy=AgePolicy())
        assert default.decision == "minor_suspected"
        assert result.policy_version != default.policy_version
        path.write_text('{"adult_from":17}')
        service.runtime_policy.cache_clear()
        with pytest.raises(RuntimeError):
            service.validate_runtime()
    finally:
        service.runtime_policy.cache_clear()


def test_default_and_explicit_policy_have_the_same_fingerprint(provider):
    default = service.screen_image(image_bytes(), policy=AgePolicy())
    explicit = service.screen_image(
        image_bytes(), policy=AgePolicy.model_validate_json(AgePolicy().model_dump_json())
    )
    assert default.policy_version == explicit.policy_version


def test_yolo_letterbox_and_class_aware_nms():
    from types import SimpleNamespace

    runtime = object.__new__(LocalAgeProvider)
    # The face and person overlap, while the duplicate face should be suppressed.
    predictions = np.array(
        [
            [224, 96, 128, 128, 0.01, 0.95],
            [224, 96, 128, 128, 0.01, 0.80],
            [224, 160, 320, 320, 0.96, 0.01],
        ],
        dtype=np.float32,
    )

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]

        def run(self, _, inputs):
            tensor = inputs["images"]
            assert tensor.shape == (1, 3, 320, 640) and tensor.dtype == np.float32
            assert tensor.flags.c_contiguous
            np.testing.assert_allclose(tensor[0, :, 200, 100], [30 / 255, 20 / 255, 10 / 255])
            return [predictions.T[None]]

    runtime._detector = Session()
    bgr = np.full((100, 200, 3), [10, 20, 30], dtype=np.uint8)
    rows = runtime._detect(bgr, 0.4)
    assert len(rows) == 2
    face_row = rows[rows[:, 5] == 1][0]
    np.testing.assert_allclose(face_row[:4], [50, 10, 90, 50], atol=0.001)
    assert face_row[4] == pytest.approx(0.95)


def test_yolo_association_is_one_to_one_and_tracks_unmatched_people(monkeypatch):
    import torch

    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    rows = np.array(
        [
            [0, 0, 100, 140, 0.95, 0],
            [110, 0, 200, 140, 0.92, 0],
            [20, 10, 60, 50, 0.90, 1],
        ],
        dtype=np.float32,
    )
    monkeypatch.setattr(runtime, "_detect", lambda *_: rows)
    scan = runtime.scan(
        np.zeros((150, 210, 3), dtype=np.uint8), max_faces=32, deadline=monotonic() + 5
    )
    assert len(scan.faces) == 1 and scan.unassessed_person_count == 1
    assert scan.faces[0].body_box == (0, 0, 100, 140)
    assert scan.faces[0].box == (20, 10, 40, 40)


@pytest.mark.parametrize("shape", [(1, 16384, 3), (16384, 1, 3)])
def test_yolo_accepts_extreme_aspect_ratios(shape):
    from types import SimpleNamespace

    runtime = object.__new__(LocalAgeProvider)

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]

        def run(self, _, inputs):
            expected = (1, 3, 32, 640) if shape[0] == 1 else (1, 3, 640, 32)
            assert inputs["images"].shape == expected
            return [np.zeros((1, 6, 1), dtype=np.float32)]

    runtime._detector = Session()
    assert runtime._detect(np.zeros(shape, dtype=np.uint8), 0.4).shape == (0, 6)


def test_yolo_detection_deadline_and_face_limit_are_visible(monkeypatch):
    import torch

    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    rows = np.array([[10, 10, 50, 50, 0.9, 1], [60, 10, 100, 50, 0.9, 1]], dtype=np.float32)
    monkeypatch.setattr(runtime, "_detect", lambda *_: rows)
    scan = runtime.scan(
        np.zeros((150, 210, 3), dtype=np.uint8), max_faces=1, deadline=monotonic() + 5
    )
    assert len(scan.faces) == 1 and MinorDetectionReason.FACE_LIMIT in scan.reasons
    expired = runtime.scan(
        np.zeros((150, 210, 3), dtype=np.uint8), max_faces=1, deadline=monotonic() - 1
    )
    assert expired.reasons == [MinorDetectionReason.TIME_LIMIT]


def test_unmatched_person_prevents_clearance_but_preserves_suspected_evidence(
    provider, monkeypatch
):
    monkeypatch.setattr(
        provider, "scan", lambda *args, **kwargs: FaceScan([face()], [], unassessed_person_count=1)
    )
    result = service.screen_image(image_bytes())
    assert result.decision == "inconclusive" and result.unassessed_person_count == 1
    assert not result.analysis_complete
    assert MinorDetectionReason.UNASSESSED_PERSON in result.reasons
    provider.ages = [12]
    assert service.screen_image(image_bytes()).decision == "minor_suspected"
