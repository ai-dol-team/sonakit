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
from pydantic import ValidationError

from sonakit.capabilities.image_age_estimation import MODULE, service
from sonakit.capabilities.image_age_estimation.models import AgePolicy, InferenceMode, SkipReason
from sonakit.capabilities.image_age_estimation.provider import (
    ASSETS,
    DETECTION_TOP_K,
    MANIFEST,
    AgeEstimate,
    DetectionBudgetExceeded,
    LocalAgeProvider,
    PersonCandidate,
    PersonScan,
    validate_age_outputs,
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


def person(x=30):
    return PersonCandidate((x, 30, 90, 110), None, 0.95, None)


class FakeProvider:
    def __init__(self, ages=()):
        self.ages = ages
        self.calls = 0

    def scan(self, rgb, **kwargs):
        return PersonScan([person(30 + index * 100) for index in range(len(self.ages))])

    def estimate_batch(self, rgb, candidates):
        self.calls += len(candidates)
        return [
            AgeEstimate(
                float(self.ages[(candidate.face_box[0] - 30) // 100]), InferenceMode.FACE_ONLY
            )
            for candidate in candidates
        ]


@pytest.fixture
def provider(monkeypatch):
    runtime = FakeProvider([30])
    monkeypatch.setattr(service, "_get_provider", lambda: runtime)
    return runtime


@pytest.mark.parametrize("ages", [[], [30], [17.999], [18], [30, 17.999]])
def test_public_age_results_through_application(provider, ages):
    from sonakit.app import app

    provider.ages = ages
    with TestClient(
        app, headers={"X-Request-ID": "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"}
    ) as client:
        response = client.post(
            "/api/v1/image/age/estimate",
            content=image_bytes(),
            headers={"Content-Type": "image/png"},
        )
    assert response.status_code == 200, response.json()
    data = response.json()
    assert set(data) == {"people"}
    assert len(data["people"]) == len(ages)
    for index, result in enumerate(data["people"]):
        assert set(result) == {"bounding_box", "estimated_age_years"}
        assert result["estimated_age_years"] == ages[index]
        assert result["bounding_box"] == pytest.approx(
            [(30 + index * 100) / 320, 30 / 240, 90 / 320, 110 / 240]
        )


@pytest.mark.parametrize(
    ("face", "body", "expected"),
    [
        ((30, 30, 90, 110), (10, 10, 200, 220), [10 / 320, 10 / 240, 200 / 320, 220 / 240]),
        (None, (10, 10, 200, 220), [10 / 320, 10 / 240, 200 / 320, 220 / 240]),
        ((30, 30, 90, 110), None, [30 / 320, 30 / 240, 90 / 320, 110 / 240]),
    ],
)
def test_public_box_prefers_body_with_face_fallback(provider, monkeypatch, face, body, expected):
    candidate = PersonCandidate(face, body, 0.9 if face else None, 0.9 if body else None)
    monkeypatch.setattr(provider, "scan", lambda *a, **kw: PersonScan([candidate]))
    monkeypatch.setattr(
        provider,
        "estimate_batch",
        lambda rgb, people: [AgeEstimate(23.25, InferenceMode.FACE_BODY) for _ in people],
    )
    result = service.estimate_image_ages(image_bytes()).model_dump(mode="json")
    assert len(result["people"]) == 1
    assert result["people"][0]["bounding_box"] == pytest.approx(expected)
    assert result["people"][0]["estimated_age_years"] == 23.25


@pytest.mark.parametrize(
    ("face_box", "body_box", "eligible"),
    [
        ((0, 0, 100, 150), None, True),
        ((0, 0, 100, 149), None, False),
        (None, (0, 0, 200, 500), True),
        (None, (0, 0, 199, 500), False),
        ((0, 0, 10, 10), (0, 0, 200, 500), True),
    ],
)
def test_area_scope_is_inclusive_and_either_modality_can_qualify(face_box, body_box, eligible):
    candidate = PersonCandidate(
        face_box, body_box, 0.9 if face_box else None, 0.9 if body_box else None
    )
    assert candidate.eligible(1000, 1000, AgePolicy()) is eligible


def test_area_filter_skips_inference_and_zero_evaluated_is_explicit(provider, monkeypatch):
    monkeypatch.setattr(
        provider,
        "scan",
        lambda *a, **kw: PersonScan([PersonCandidate((0, 0, 5, 5), None, 0.9, None)]),
    )
    result = service.analyze_image(image_bytes())
    assert result.evaluated_person_count == 0 and result.skipped_person_count == 1
    assert result.persons[0].skip_reason == SkipReason.AREA and provider.calls == 0


def test_quality_does_not_add_business_gates(provider):
    out = BytesIO()
    Image.new("RGB", (320, 240), "white").save(out, format="PNG")
    result = service.analyze_image(out.getvalue())
    assert result.evaluated_person_count == 1 and provider.calls == 1


def test_no_usable_crop_is_skipped_but_inference_exception_is_an_error(provider, monkeypatch):
    monkeypatch.setattr(provider, "estimate_batch", lambda rgb, people: [None] * len(people))
    result = service.analyze_image(image_bytes())
    assert result.skipped_person_count == 1
    assert result.persons[0].skip_reason == SkipReason.NO_CROP

    def fail(*a):
        raise RuntimeError("private model detail")

    monkeypatch.setattr(provider, "estimate_batch", fail)
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.status_code == 500 and exc.value.code == "age_inference_failed"
    assert exc.value.diagnostics is None and "private" not in str(exc.value)
    monkeypatch.setattr(service, "_get_provider", fail)
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.code == "age_unavailable"


@pytest.mark.parametrize("first_age", [10, 30])
def test_timeout_never_becomes_a_partial_success(provider, monkeypatch, first_age):
    provider.ages = [first_age, 30]
    clock = [0.0]
    monkeypatch.setattr(service, "monotonic", lambda: clock[0])
    original = provider.estimate_batch

    def slow(rgb, candidate):
        result = original(rgb, candidate)
        if provider.calls == 2:
            clock[0] = 1000
        return result

    monkeypatch.setattr(provider, "estimate_batch", slow)
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.status_code == 504 and exc.value.code == "image_processing_timeout"
    assert exc.value.diagnostics is None


def test_processing_limits_return_errors(provider, monkeypatch):
    monkeypatch.setattr(
        provider,
        "scan",
        lambda *a, **kw: PersonScan([person() for _ in range(service.MAX_PERSONS + 1)]),
    )
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.status_code == 422 and exc.value.code == "age_estimation_limit_exceeded"
    assert exc.value.reason is None
    assert provider.calls == 0

    def excessive(*a, **kw):
        raise DetectionBudgetExceeded

    monkeypatch.setattr(provider, "scan", excessive)
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.status_code == 422
    assert exc.value.code == "age_estimation_limit_exceeded"
    assert exc.value.reason is None


@pytest.mark.parametrize("age", [float("nan"), float("inf"), -1, 123])
def test_invalid_estimate_returns_error(provider, age):
    provider.ages = [age]
    with pytest.raises(CapabilityError) as exc:
        service.analyze_image(image_bytes())
    assert exc.value.code == "age_inference_failed"


def test_policy_is_strict_and_fingerprinted(provider, monkeypatch, tmp_path):
    for old in ({"min_sharpness": 30}, {"suspected_below": 16}, {"age_threshold": 15}):
        with pytest.raises(ValidationError):
            AgePolicy(**old)
    path = tmp_path / "policy.json"
    path.write_text('{"min_face_area_ratio":0.5}')
    monkeypatch.setattr(service._settings, "age_estimation_config_path", str(path))
    service.runtime_policy.cache_clear()
    try:
        scoped = service.analyze_image(image_bytes())
        baseline = service.analyze_image(image_bytes(), policy=AgePolicy())
        assert scoped.evaluated_person_count == 0 and baseline.evaluated_person_count == 1
        assert scoped.policy_version != baseline.policy_version
        path.write_text('{"min_face_area_ratio":2}')
        service.runtime_policy.cache_clear()
        with pytest.raises(RuntimeError):
            service.validate_runtime()
    finally:
        service.runtime_policy.cache_clear()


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
        validate_age_outputs(raw, 1)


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


@pytest.mark.parametrize(
    ("face_box", "body_box", "mode"),
    [
        ((30, 30, 30, 30), (10, 10, 130, 130), InferenceMode.FACE_BODY),
        ((30, 30, 30, 30), None, InferenceMode.FACE_ONLY),
        (None, (10, 10, 130, 130), InferenceMode.BODY_ONLY),
    ],
)
def test_provider_uses_official_modality_inputs(monkeypatch, face_box, body_box, mode):
    import torch

    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    rgb = np.full((150, 160, 3), [100, 110, 120], dtype=np.uint8)
    seen = []

    def processor(*, images):
        seen.append(images[0])
        return {"pixel_values": torch.zeros((1, 3, 384, 384))}

    runtime._processor = processor
    monkeypatch.setattr(runtime, "_forward_age_batch", lambda face, body, count: [23.0] * count)
    candidate = PersonCandidate(
        face_box,
        body_box,
        0.9 if face_box else None,
        0.9 if body_box else None,
        (((30, 30, 30, 30), False),) if face_box else (),
    )
    estimate = runtime.estimate_batch(rgb, [candidate])
    assert estimate == [AgeEstimate(23.0, mode)]
    assert (seen[0] is not None) == (face_box is not None)
    assert (seen[1] is not None) == (body_box is not None)
    if face_box:
        np.testing.assert_array_equal(seen[0], rgb[30:60, 30:60, ::-1])
    if body_box:
        assert seen[1].shape == (130, 130, 3)
        np.testing.assert_array_equal(seen[1][0, 0], [120, 110, 100])
        if face_box:
            assert not seen[1][20:50, 20:50].any()


def test_provider_skips_an_unusable_body_without_fabricating_missing_inputs(monkeypatch):
    runtime = object.__new__(LocalAgeProvider)
    monkeypatch.setattr(
        runtime, "_forward_age_batch", lambda *a: pytest.fail("No usable model input")
    )
    assert runtime.estimate_batch(
        np.zeros((150, 160, 3), dtype=np.uint8),
        [PersonCandidate(None, (0, 0, 30, 30), None, 0.9)],
    ) == [None]


def test_yolo_preserves_small_context_and_deduplicates_matched_people(monkeypatch):
    import torch

    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    rows = np.array(
        [[0, 0, 100, 140, 0.95, 0], [110, 0, 200, 140, 0.92, 0], [20, 10, 22, 12, 0.90, 1]],
        dtype=np.float32,
    )
    monkeypatch.setattr(runtime, "_detect", lambda *a: rows)
    scan = runtime.scan(np.zeros((150, 210, 3), dtype=np.uint8), deadline=monotonic() + 5)
    assert len(scan.persons) == 2
    assert scan.persons[0].face_box == (20, 10, 2, 2) and scan.persons[0].body_box == (
        0,
        0,
        100,
        140,
    )
    assert scan.persons[0].eligible(210, 150, AgePolicy())
    assert scan.persons[1].face_box is None and scan.persons[1].body_box == (110, 0, 90, 140)
    assert ((20, 10, 2, 2), False) in scan.persons[1].occluders


def test_yolo_detection_budgets_and_deadline_are_errors(monkeypatch):
    import torch

    runtime = object.__new__(LocalAgeProvider)
    runtime._torch = torch
    rows = np.tile([0, 0, 100, 100, 0.9, 0], (DETECTION_TOP_K + 1, 1))
    monkeypatch.setattr(runtime, "_detect", lambda *a: rows)
    rgb = np.zeros((150, 210, 3), dtype=np.uint8)
    with pytest.raises(DetectionBudgetExceeded):
        runtime.scan(rgb, deadline=monotonic() + 5)
    with pytest.raises(TimeoutError):
        runtime.scan(rgb, deadline=monotonic() - 1)


@pytest.mark.skipif(
    not all((ASSETS / name).is_file() for name in MANIFEST["artifacts"]),
    reason="Prepare verified age models to enable real inference",
)
def test_real_models_run_without_network(monkeypatch):
    def no_network(*a, **kw):
        pytest.fail("Runtime must never connect to the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    runtime = LocalAgeProvider(ASSETS)
    monkeypatch.setattr(service, "_get_provider", lambda: runtime)
    out = BytesIO()
    Image.new("RGB", (256, 256), "gray").save(out, format="PNG")
    empty = service.analyze_image(out.getvalue())
    assert empty.evaluated_person_count == 0
    rgb = np.asarray(Image.open(BytesIO(image_bytes())))
    for face_crop, body_crop in ((rgb, None), (None, rgb), (rgb, rgb)):
        assert 0 <= runtime._infer_batch([face_crop], [body_crop])[0] <= 122
    fixture = Path(__file__).parent / "fixtures/age/astronaut.png"
    single = service.analyze_image(fixture.read_bytes())
    assert single.evaluated_person_count == 1
    with Image.open(fixture) as original:
        group = Image.new("RGB", (1600, 512), "gray")
        group.paste(original, (0, 0))
        group.paste(original, (1024, 0))
        out = BytesIO()
        group.save(out, format="PNG")
    multiple = service.analyze_image(out.getvalue())
    assert multiple.evaluated_person_count == 2


def test_exif_orientation_and_empty_result(provider):
    provider.ages = []
    out = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 80), "gray").save(out, format="JPEG", exif=exif)
    result = service.analyze_image(out.getvalue())
    assert (result.width, result.height) == (80, 40)
    assert result.evaluated_person_count == 0


def test_startup_rejects_missing_or_tampered_weights(tmp_path):
    with pytest.raises(RuntimeError, match="missing or invalid"):
        verify_models(tmp_path)
    name, spec = next(iter(MANIFEST["artifacts"].items()))
    (tmp_path / name).write_bytes(b"x" * spec["size"])
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        verify_models(tmp_path)


def age_app():
    app = FastAPI()
    app.add_middleware(ResourceMiddleware, paths=frozenset({"/api/v1/image/age/estimate"}))
    app.include_router(MODULE.router, prefix=f"/api/v1{MODULE.prefix}")

    @app.exception_handler(CapabilityError)
    async def handle(_request: Request, exc: CapabilityError):
        return JSONResponse(status_code=exc.status_code, content={"code": exc.code})

    return app


def test_api_and_image_error_contract(provider):
    with TestClient(age_app()) as client:
        response = client.post(
            "/api/v1/image/age/estimate",
            files={"file": ("not-an-extension", image_bytes(), "application/octet-stream")},
        )
        assert response.status_code == 200
        assert response.json()["people"][0]["estimated_age_years"] == 30
        invalid = client.post(
            "/api/v1/image/age/estimate", files={"file": ("fake.png", b"invalid", "image/png")}
        )
        assert invalid.status_code == 400
        assert invalid.json()["code"] == "invalid_image"


def test_busy_inference_does_not_starve_other_capabilities(provider, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 2.0)
    release = threading.Event()
    app = age_app()

    @app.get("/probe")
    async def probe():
        return await anyio.to_thread.run_sync(lambda: {"ok": True})

    async def exercise():
        started = anyio.Event()
        result = service.prepare_age_image(image_bytes())

        def block(*args, **kwargs):
            anyio.from_thread.run_sync(started.set)
            assert release.wait(3)
            return result

        monkeypatch.setattr(router, "prepare_age_image", block)
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:

                async def post():
                    response = await client.post(
                        "/api/v1/image/age/estimate", files={"file": ("x.png", image_bytes())}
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
                                "/api/v1/image/age/estimate",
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
                            "/api/v1/image/age/estimate",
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
    router_module = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    monkeypatch.setattr(router_module, "detection_duration_hint", lambda _: 0.01)
    monkeypatch.setattr(router_module, "batch_duration_hint", lambda _: 0.01)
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
                    "/api/v1/image/age/estimate",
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
                    "/api/v1/image/age/estimate", files={"file": ("x.png", payload)}
                )
                assert fast.status_code == 200
                assert not timed_out.is_set()

            recovered = await client.post(
                "/api/v1/image/age/estimate", files={"file": ("x.png", payload)}
            )
            assert recovered.status_code == 200
            assert provider.calls == 2

    anyio.run(exercise)


def test_disconnected_queued_request_releases_its_buffer_without_inference(provider, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    payload = image_bytes()
    prefix = b'--photo\r\nContent-Disposition: form-data; name="file"; filename="test.png"\r\n\r\n'
    body = prefix + payload + b"\r\n--photo--\r\n"
    result = service.prepare_age_image(payload)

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
            response = await router.estimate(request)
            if expected == 499:
                assert response.status_code == expected
                response_finished.set()
            else:
                assert len(response.people) == len(result.persons)

        monkeypatch.setattr(router, "prepare_age_image", detect)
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


def test_full_application_age_request_id_and_failure_contract(monkeypatch):
    from sonakit.app import app

    def unavailable():
        raise RuntimeError("missing weights")

    monkeypatch.setattr(service, "_get_provider", unavailable)
    # No context manager: isolate the request contract from other model startup checks.
    client = TestClient(app)
    try:
        missing_id = client.post(
            "/api/v1/image/age/estimate", files={"file": ("source.png", image_bytes())}
        )
        assert missing_id.status_code == 400
        request_id = "4bf92f35-77b3-4daa-b3ce-929d0e0e4736"
        failed = client.post(
            "/api/v1/image/age/estimate",
            files={"file": ("source.png", image_bytes())},
            headers={"X-Request-ID": request_id},
        )
        assert failed.status_code == 503
        assert failed.json()["code"] == "age_unavailable"
        assert failed.json()["request_id"] == request_id
        assert failed.headers["x-request-id"] == request_id
    finally:
        client.close()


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


def test_public_results_keep_skipped_people_without_diagnostics(provider, monkeypatch):
    candidates = [person(), PersonCandidate((0, 0, 5, 5), None, 0.9, None)]
    monkeypatch.setattr(provider, "scan", lambda *a, **kw: PersonScan(candidates))
    monkeypatch.setattr(provider, "estimate_batch", lambda rgb, people: [None] * len(people))
    with TestClient(age_app()) as client:
        response = client.post(
            "/api/v1/image/age/estimate",
            content=image_bytes(),
            headers={"Content-Type": "image/png"},
        )
    assert response.status_code == 200
    assert response.json() == {
        "people": [
            {
                "bounding_box": [30 / 320, 30 / 240, 90 / 320, 110 / 240],
                "estimated_age_years": None,
            },
            {"bounding_box": [0, 0, 5 / 320, 5 / 240], "estimated_age_years": None},
        ]
    }


def test_public_coordinates_use_oriented_image_dimensions(provider, monkeypatch):
    output = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 80), "gray").save(output, format="JPEG", exif=exif)

    def scan(rgb, **kwargs):
        assert rgb.shape == (40, 80, 3)
        return PersonScan([PersonCandidate((40, 10, 20, 20), None, 0.9, None)])

    monkeypatch.setattr(provider, "scan", scan)
    monkeypatch.setattr(
        provider,
        "estimate_batch",
        lambda rgb, people: [AgeEstimate(32, InferenceMode.FACE_ONLY) for _ in people],
    )
    assert service.estimate_image_ages(output.getvalue()).model_dump(mode="json") == {
        "people": [{"bounding_box": [0.5, 0.25, 0.25, 0.5], "estimated_age_years": 32}]
    }


def test_active_disconnect_stops_remaining_people_and_releases_resources(provider, monkeypatch):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    original_watch = router.run_until_disconnect
    original_estimate = provider.estimate_batch
    provider.ages = [30] * (service.AGE_BATCH_SIZE + 1)
    monkeypatch.setattr(
        provider, "scan", lambda *a, **kw: PersonScan([person()] * len(provider.ages))
    )
    payload = image_bytes()
    cancellation_observed = threading.Event()

    async def exercise():
        disconnected = anyio.Event()

        async def observe_disconnect(request, operation, *, on_disconnect):
            def signal():
                on_disconnect()
                cancellation_observed.set()

            return await original_watch(request, operation, on_disconnect=signal)

        def estimate(rgb, candidate):
            result = original_estimate(rgb, candidate)
            anyio.from_thread.run_sync(disconnected.set)
            assert cancellation_observed.wait(3)
            return result

        def request(*, leave):
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": payload, "more_body": False}
                await leave.wait()
                return {"type": "http.disconnect"}

            return Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/api/v1/image/age/estimate",
                    "headers": [(b"content-type", b"image/png")],
                    "state": {},
                },
                receive,
            )

        monkeypatch.setattr(router, "run_until_disconnect", observe_disconnect)
        monkeypatch.setattr(provider, "estimate_batch", estimate)
        with anyio.fail_after(5):
            response = await router.estimate(request(leave=disconnected))
        assert response.status_code == 499
        assert provider.calls == service.AGE_BATCH_SIZE
        scheduler = get_scheduler()
        assert not scheduler._active and not scheduler._waiting

        monkeypatch.setattr(provider, "estimate_batch", original_estimate)
        recovered = await router.estimate(request(leave=anyio.Event()))
        assert len(recovered.people) == len(provider.ages)
        assert provider.calls == service.AGE_BATCH_SIZE + len(provider.ages)
        assert not scheduler._active and not scheduler._waiting

    anyio.run(exercise)


@pytest.mark.parametrize(("memory_budget", "expected_batches"), [(None, 2), (160 * 1024 * 1024, 3)])
def test_public_request_schedules_bounded_batches_and_retains_only_rgb(
    provider, monkeypatch, memory_budget, expected_batches
):
    router = importlib.import_module("sonakit.capabilities.image_age_estimation.router")
    original_run = router.run_work
    if memory_budget is not None:
        from sonakit.core.resources import Scheduler

        monkeypatch.setattr(Scheduler, "available_memory", property(lambda _: memory_budget))
    provider.ages = [30] * (service.AGE_BATCH_SIZE + 1)
    monkeypatch.setattr(
        provider, "scan", lambda *a, **kw: PersonScan([person()] * len(provider.ages))
    )
    stages = []
    schedulers = []

    async def observe(request, work, **kwargs):
        scheduler = get_scheduler()
        schedulers.append(scheduler)
        stages.append(kwargs["kind"])
        if kwargs["kind"] == "image_age_batch":
            held = [lease for lease in scheduler._active if lease.job.kind == "image_age_detection"]
            assert len(held) == 1
            assert held[0].job.demand.cpu == 0
            assert held[0].job.demand.memory == 320 * 240 * 3
        return await original_run(request, work, **kwargs)

    monkeypatch.setattr(router, "run_work", observe)
    with TestClient(age_app()) as client:
        reply = client.post(
            "/api/v1/image/age/estimate",
            content=image_bytes(),
            headers={"Content-Type": "image/png"},
        )
    assert reply.status_code == 200, reply.json()
    assert len(reply.json()["people"]) == len(provider.ages)
    assert stages == ["image_probe", "image_age_detection"] + ["image_age_batch"] * expected_batches
    assert not schedulers[-1]._active and not schedulers[-1]._waiting
