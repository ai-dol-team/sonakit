from __future__ import annotations

import io
import threading

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from sonakit.capabilities.image_nudity import MODULE, service
from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError


class FakeDetector:
    def __init__(self) -> None:
        self.predictions: list[dict] = []
        self.images: list[np.ndarray] = []
        self.error: Exception | None = None

    def detect(self, image: np.ndarray) -> list[dict]:
        self.images.append(image.copy())
        if self.error:
            raise self.error
        return self.predictions


@pytest.fixture
def detector(monkeypatch: pytest.MonkeyPatch) -> FakeDetector:
    fake = FakeDetector()
    monkeypatch.setattr(service, "_get_detector", lambda: fake)
    return fake


@pytest.fixture
def client(detector: FakeDetector) -> TestClient:
    app = FastAPI()
    app.include_router(MODULE.router, prefix=f"/api/v1{MODULE.prefix}")

    @app.exception_handler(CapabilityError)
    async def handle_error(_request: Request, exc: CapabilityError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"code": exc.code, "detail": exc.detail}
        )

    with TestClient(app) as test_client:
        yield test_client


def image_bytes(
    image_format: str = "PNG", *, rgba: bool = False, color: tuple = (15, 90, 170)
) -> bytes:
    output = io.BytesIO()
    image = Image.new("RGBA" if rgba else "RGB", (80, 60), color)
    if image_format == "PNG":
        info = PngImagePlugin.PngInfo()
        info.add_text("private", "must be removed")
        image.save(output, format=image_format, pnginfo=info)
    else:
        image.save(output, format=image_format)
    return output.getvalue()


def prediction(label: str, score: float = 0.9, box: list[int] | None = None) -> dict:
    return {"class": label, "score": score, "box": box if box is not None else [10, 10, 20, 20]}


def post(client: TestClient, action: str = "detect", *, data=None, source=None):
    return client.post(
        f"/api/v1/image/nudity/{action}",
        files={"file": ("source.bin", source or image_bytes(), "application/octet-stream")},
        data=data,
    )


def test_detect_returns_regions_without_image_level_verdict(client, detector) -> None:
    detector.predictions = [prediction("FACE_FEMALE"), prediction("BELLY_EXPOSED", 0.6)]
    response = post(client)
    assert response.status_code == 200
    payload = response.json()
    assert (payload["width"], payload["height"], payload["count"]) == (80, 60, 2)
    assert payload["model"]
    assert payload["detections"][0] == {
        "class": "FACE_FEMALE",
        "score": 0.9,
        "box": [10, 10, 20, 20],
    }
    assert "unsafe" not in payload


def test_score_and_repeated_class_filters(client, detector) -> None:
    detector.predictions = [
        prediction("FACE_FEMALE", 0.95),
        prediction("BELLY_EXPOSED", 0.9),
        prediction("BUTTOCKS_EXPOSED", 0.6),
    ]
    response = post(
        client, data={"min_score": "0.8", "classes": ["BELLY_EXPOSED", "BUTTOCKS_EXPOSED"]}
    )
    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["detections"][0]["class"] == "BELLY_EXPOSED"


def test_no_regions_is_success(client, detector) -> None:
    response = post(client)
    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert response.json()["detections"] == []


@pytest.mark.parametrize(
    "data",
    [
        {"min_score": "0.24"},
        {"min_score": "1.01"},
        {"min_score": "nan"},
        {"classes": "invalid"},
        {"classes": ["FACE_FEMALE"] * 19},
    ],
)
@pytest.mark.parametrize("action", ["detect", "censor"])
def test_invalid_parameters_rejected(client, detector, data, action) -> None:
    response = post(client, action, data=data)
    assert response.status_code == 422
    assert detector.images == []


@pytest.mark.parametrize("action", ["detect", "censor"])
@pytest.mark.parametrize(
    ("source", "status", "code"),
    [
        (b"corrupt image", 400, "invalid_image"),
        (image_bytes("GIF"), 415, "unsupported_image_format"),
    ],
)
def test_input_validation_precedes_inference(
    client, detector, action, source, status, code
) -> None:
    response = post(client, action, source=source)
    assert response.status_code == status
    assert response.json()["code"] == code
    assert detector.images == []


def test_upload_limit(client, detector) -> None:
    response = post(client, source=b"x" * (get_settings().max_upload_bytes + 1))
    assert response.status_code == 413
    assert response.json()["code"] == "image_too_large"
    assert detector.images == []


def test_exif_orientation_applied_before_inference(client, detector) -> None:
    image = Image.new("RGB", (80, 60), "red")
    exif = Image.Exif()
    exif[274] = 6
    output = io.BytesIO()
    image.save(output, format="JPEG", exif=exif)
    detector.predictions = [prediction("FACE_MALE", box=[0, 0, 10, 20])]
    response = post(client, source=output.getvalue())
    assert response.status_code == 200
    assert (response.json()["width"], response.json()["height"]) == (60, 80)
    assert detector.images[-1].shape == (80, 60, 3)
    assert response.json()["detections"][0]["box"] == [0, 0, 10, 20]


def test_model_input_uses_bgr_and_composites_transparency(client, detector) -> None:
    assert post(client).status_code == 200
    assert detector.images[-1][0, 0].tolist() == [170, 90, 15]
    assert post(client, source=image_bytes(rgba=True, color=(200, 0, 0, 0))).status_code == 200
    assert detector.images[-1][0, 0].tolist() == [255, 255, 255]


def test_detection_boxes_intersect_image_and_empty_boxes_are_discarded(client, detector) -> None:
    detector.predictions = [
        prediction("BELLY_EXPOSED", box=[-5, -4, 20, 20]),
        prediction("BUTTOCKS_EXPOSED", box=[70, 50, 20, 20]),
        prediction("FACE_FEMALE", box=[90, 10, 10, 10]),
        prediction("FACE_MALE", box=[5, 5, 0, 10]),
    ]
    response = post(client)
    assert response.status_code == 200
    assert [item["box"] for item in response.json()["detections"]] == [
        [0, 0, 15, 16],
        [70, 50, 10, 10],
    ]


def test_default_censor_masks_sensitive_regions_but_leaves_face(client, detector) -> None:
    detector.predictions = [
        prediction("FACE_FEMALE", box=[0, 0, 5, 5]),
        prediction("FEMALE_BREAST_EXPOSED", box=[10, 10, 20, 20]),
        prediction("BELLY_EXPOSED", box=[40, 40, 10, 10]),
    ]
    response = post(client, "censor")
    assert response.status_code == 200
    assert response.headers["x-censored-count"] == "1"
    assert response.headers["x-image-width"] == "80"
    assert response.headers["x-image-height"] == "60"
    image = Image.open(io.BytesIO(response.content))
    assert image.getpixel((10, 10)) == (0, 0, 0)
    assert image.getpixel((29, 29)) == (0, 0, 0)
    assert image.getpixel((30, 30)) == (15, 90, 170)
    assert image.getpixel((0, 0)) == (15, 90, 170)
    assert "private" not in image.info


def test_explicit_censor_classes_and_alpha_preservation(client, detector) -> None:
    detector.predictions = [
        prediction("FACE_FEMALE"),
        prediction("FEMALE_BREAST_EXPOSED", box=[40, 40, 10, 10]),
    ]
    response = post(
        client,
        "censor",
        data={"classes": "FACE_FEMALE"},
        source=image_bytes(rgba=True, color=(15, 90, 170, 120)),
    )
    assert response.status_code == 200
    image = Image.open(io.BytesIO(response.content))
    assert image.getpixel((15, 15)) == (0, 0, 0, 255)
    assert image.getpixel((45, 45)) == (15, 90, 170, 120)


@pytest.mark.parametrize(
    ("image_format", "media_type"),
    [("JPEG", "image/jpeg"), ("PNG", "image/png"), ("WEBP", "image/webp")],
)
def test_censor_preserves_source_format_and_dimensions(client, detector, image_format, media_type):
    response = post(client, "censor", source=image_bytes(image_format))
    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    assert response.headers["x-censored-count"] == "0"
    image = Image.open(io.BytesIO(response.content))
    assert image.format == image_format
    assert image.size == (80, 60)


def test_inference_failure_is_not_reported_as_safe(client, detector) -> None:
    detector.error = RuntimeError("private runtime details")
    response = post(client)
    assert response.status_code == 503
    assert response.json()["code"] == "nudity_inference_failed"
    assert "private runtime details" not in response.text
    detector.error = None
    assert post(client).status_code == 200


def test_runtime_validation_fails_for_broken_model(monkeypatch) -> None:
    def broken_model():
        raise ValueError("broken model")

    monkeypatch.setattr(service, "_get_detector", broken_model)
    with pytest.raises(RuntimeError, match="Nudity detection requires"):
        service.validate_runtime()


def test_model_initialization_is_shared_under_concurrent_access(monkeypatch, tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    instances = []

    class Detector:
        def __init__(self, **kwargs):
            self.warmups = 0
            self.options = kwargs
            instances.append(self)

        def detect(self, image):
            self.warmups += 1
            return []

    model_path = tmp_path / "640m.onnx"
    model_path.write_bytes(b"fake weights")
    monkeypatch.setattr(service, "_DEFAULT_MODEL_PATH", model_path)
    monkeypatch.setattr(service, "_CpuNudeDetector", Detector)
    monkeypatch.setattr(service, "_detector", None)
    monkeypatch.setattr(service._settings, "nudity_model_path", None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        detectors = list(pool.map(lambda _: service._get_detector(), range(8)))
    assert len(instances) == 1
    assert all(detector is instances[0] for detector in detectors)
    assert instances[0].warmups == 1
    assert instances[0].options == {"model_path": str(model_path), "inference_resolution": 640}


def test_failed_warmup_does_not_publish_a_broken_detector(monkeypatch, tmp_path) -> None:
    class BrokenDetector:
        def __init__(self, **kwargs):
            pass

        def detect(self, image):
            raise RuntimeError("invalid model")

    model_path = tmp_path / "640m.onnx"
    model_path.write_bytes(b"fake weights")
    monkeypatch.setattr(service, "_DEFAULT_MODEL_PATH", model_path)
    monkeypatch.setattr(service, "_CpuNudeDetector", BrokenDetector)
    monkeypatch.setattr(service, "_detector", None)
    monkeypatch.setattr(service._settings, "nudity_model_path", None)
    with pytest.raises(RuntimeError):
        service._get_detector()
    assert service._detector is None


def test_unavailable_model_returns_503_without_success_payload(client, monkeypatch) -> None:
    def missing_model():
        raise FileNotFoundError("private model path")

    monkeypatch.setattr(service, "_get_detector", missing_model)
    response = post(client)
    assert response.status_code == 503
    assert response.json()["code"] == "nudity_unavailable"
    assert "private model path" not in response.text


def test_cpu_detector_uses_one_native_thread_per_call(monkeypatch):
    from types import SimpleNamespace

    observed = {}

    def session(model_path, *, sess_options, providers):
        observed.update(
            model_path=model_path,
            intra=sess_options.intra_op_num_threads,
            inter=sess_options.inter_op_num_threads,
            providers=providers,
        )
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="image")])

    monkeypatch.setattr(service, "InferenceSession", session)
    detector = service._CpuNudeDetector("/models/640m.onnx", service._INFERENCE_RESOLUTION)
    assert observed == {
        "model_path": "/models/640m.onnx",
        "intra": 1,
        "inter": 1,
        "providers": ["CPUExecutionProvider"],
    }
    assert (detector.input_width, detector.input_height, detector.input_name) == (640, 640, "image")


def test_missing_bundled_model_fails_startup_before_runtime_creation(monkeypatch, tmp_path):
    def unexpected_runtime(**kwargs):
        pytest.fail("A missing model must be rejected before constructing the ONNX runtime")

    monkeypatch.setattr(service, "_CpuNudeDetector", unexpected_runtime)
    monkeypatch.setattr(service, "_DEFAULT_MODEL_PATH", tmp_path / "missing.onnx")
    monkeypatch.setattr(service, "_detector", None)
    monkeypatch.setattr(service._settings, "nudity_model_path", None)
    with pytest.raises(RuntimeError, match="Nudity detection requires"):
        service.validate_runtime()
    assert service._detector is None


def test_async_admission_limits_both_routes_without_starving_shared_threadpool(monkeypatch):
    import importlib

    import anyio
    import httpx

    from sonakit.capabilities.image_nudity.models import DetectionResponse
    from sonakit.core.resource_probe import MIB, ResourceSample
    from sonakit.core.resources import Scheduler, _scheduler

    router_module = importlib.import_module("sonakit.capabilities.image_nudity.router")
    monkeypatch.setattr(service._settings, "image_request_timeout_seconds", 0.3)
    release = threading.Event()
    active = 0
    peak_active = 0
    count_lock = threading.Lock()

    class OneCpu:
        def sample(self, _now):
            return ResourceSample(1.0, 2048 * MIB, 1536 * MIB, 128, 128 * MIB)

    async def exercise():
        _scheduler.set(Scheduler(OneCpu()))
        started = anyio.Event()
        completed = anyio.Event()
        first_responses = []

        def blocked_detection(*args, **kwargs):
            nonlocal active, peak_active
            with count_lock:
                active += 1
                peak_active = max(active, peak_active)
            anyio.from_thread.run_sync(started.set)
            try:
                if not release.wait(timeout=3):
                    raise RuntimeError("Test failed to release inference")
                return DetectionResponse(width=80, height=60, count=0, model="fake", detections=[])
            finally:
                with count_lock:
                    active -= 1

        monkeypatch.setattr(router_module, "detect_image", blocked_detection)
        monkeypatch.setattr(router_module, "censor_image", blocked_detection)
        app = FastAPI()
        app.include_router(MODULE.router, prefix=f"/api/v1{MODULE.prefix}")

        @app.exception_handler(CapabilityError)
        async def handle_error(_request: Request, exc: CapabilityError):
            return JSONResponse(status_code=exc.status_code, content={"code": exc.code})

        @app.get("/shared-threadpool-probe")
        async def probe():
            return await anyio.to_thread.run_sync(lambda: {"ready": True})

        # A single shared token makes accidental use of the default limiter observable.
        shared_limiter = anyio.to_thread.current_default_thread_limiter()
        previous_tokens = shared_limiter.total_tokens
        shared_limiter.total_tokens = 1
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as async_client:

                async def first_request():
                    first_responses.append(
                        await async_client.post(
                            "/api/v1/image/nudity/detect",
                            files={"file": ("source.png", image_bytes(), "image/png")},
                        )
                    )
                    completed.set()

                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(first_request)
                    try:
                        with anyio.fail_after(1):
                            await started.wait()
                        for route in ("detect", "censor"):
                            with anyio.fail_after(0.75):
                                busy = await async_client.post(
                                    f"/api/v1/image/nudity/{route}",
                                    files={"file": ("source.png", image_bytes(), "image/png")},
                                )
                            assert busy.status_code == 503
                            assert busy.json()["code"] == "resource_busy"
                        with anyio.fail_after(0.75):
                            probe_response = await async_client.get("/shared-threadpool-probe")
                        assert probe_response.json() == {"ready": True}
                        assert peak_active == 1
                    finally:
                        release.set()
                    with anyio.fail_after(1):
                        await completed.wait()
                assert first_responses[0].status_code == 504
                assert first_responses[0].json()["code"] == "image_processing_timeout"
                # Admission is returned after completion rather than stuck busy forever.
                monkeypatch.setattr(get_settings(), "image_request_timeout_seconds", 2.0)
                with anyio.fail_after(1):
                    recovered = await async_client.post(
                        "/api/v1/image/nudity/detect",
                        files={"file": ("source.png", image_bytes(), "image/png")},
                    )
                assert recovered.status_code == 200
                assert active == 0
        finally:
            release.set()
            shared_limiter.total_tokens = previous_tokens

    anyio.run(exercise)
