from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from nudenet import NudeDetector
from PIL import Image, ImageDraw

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.media.images import (
    ImageFormat,
    decode_image,
    encode_image,
    ensure_upload_size,
    flatten_alpha,
    image_processing_semaphore,
)

from .models import DEFAULT_CENSOR_CLASSES, Detection, DetectionResponse, NudityClass

_settings = get_settings()
_DEFAULT_MODEL_PATH = Path(__file__).parent / "assets" / "640m.onnx"
_detector: NudeDetector | None = None
_detector_lock = threading.Lock()
nudity_processing_semaphore = threading.BoundedSemaphore(_settings.nudity_concurrency)
nudity_admission_deadline: ContextVar[float | None] = ContextVar(
    "nudity_admission_deadline", default=None
)


@dataclass(frozen=True, slots=True)
class CensoredImage:
    content: bytes
    output_format: ImageFormat
    width: int
    height: int
    count: int


def _get_detector() -> NudeDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            model_path = (
                Path(_settings.nudity_model_path)
                if _settings.nudity_model_path
                else _DEFAULT_MODEL_PATH
            )
            if not model_path.is_file():
                raise RuntimeError(
                    "NudeNet model missing. Run python scripts/download_nudity_model.py "
                    "or configure SONAKIT_NUDITY_MODEL_PATH."
                )
            if not _settings.nudity_model_path and _settings.nudity_inference_resolution != 640:
                raise RuntimeError("The bundled 640m model requires 640px inference.")
            candidate = NudeDetector(
                model_path=str(model_path),
                inference_resolution=_settings.nudity_inference_resolution,
            )
            # Verify the actual model shape and runtime before publishing the shared instance.
            candidate.detect(np.zeros((32, 32, 3), dtype=np.uint8))
            _detector = candidate
        return _detector


def validate_runtime() -> None:
    try:
        _get_detector()
    except Exception as exc:
        raise RuntimeError("Nudity detection requires a working NudeNet ONNX model.") from exc


@contextmanager
def _processing_slot() -> Iterator[None]:
    # The two gates share one admission deadline. Never hold a general image slot while
    # waiting for the more restrictive inference gate.
    deadline = nudity_admission_deadline.get()
    if deadline is None:
        deadline = monotonic() + _settings.nudity_queue_timeout_seconds
    if not nudity_processing_semaphore.acquire(timeout=max(0.0, deadline - monotonic())):
        raise CapabilityError(
            "nudity_busy", "Nudity processing capacity is busy. Retry later.", 503
        )
    try:
        if not image_processing_semaphore.acquire(timeout=max(0.0, deadline - monotonic())):
            raise CapabilityError(
                "nudity_busy", "Image processing capacity is busy. Retry later.", 503
            )
        try:
            yield
        finally:
            image_processing_semaphore.release()
    finally:
        nudity_processing_semaphore.release()


def _detect(
    image: Image.Image, min_score: float, classes: list[NudityClass] | None
) -> list[Detection]:
    try:
        detector = _get_detector()
    except Exception as exc:
        raise CapabilityError(
            "nudity_unavailable", "The nudity model is unavailable.", 503
        ) from exc

    # Composite transparency consistently for inference; keep the original alpha for output.
    bgr = cv2.cvtColor(np.asarray(flatten_alpha(image, "#FFFFFF")), cv2.COLOR_RGB2BGR)
    selected = set(classes) if classes is not None else None
    try:
        predictions = detector.detect(bgr)
        results = []
        for raw in predictions:
            x, y, width, height = (int(value) for value in raw["box"])
            right, bottom = min(image.width, x + width), min(image.height, y + height)
            left, top = max(0, x), max(0, y)
            if right <= left or bottom <= top:
                continue
            detection = Detection.model_validate(
                {**raw, "box": (left, top, right - left, bottom - top)}
            )
            if detection.score < min_score:
                continue
            if selected is not None and detection.class_name not in selected:
                continue
            results.append(detection)
        return results
    except Exception as exc:
        # A failed detector must never be reported as a successful empty detection.
        raise CapabilityError("nudity_inference_failed", "Nudity inference failed.", 503) from exc


def detect_image(
    data: bytes, *, min_score: float = 0.5, classes: list[NudityClass] | None = None
) -> DetectionResponse:
    ensure_upload_size(data)
    with _processing_slot():
        decoded = decode_image(data)
        detections = _detect(decoded.image, min_score, classes)
        return DetectionResponse(
            width=decoded.image.width,
            height=decoded.image.height,
            count=len(detections),
            model=(
                f"custom-{_settings.nudity_inference_resolution}"
                if _settings.nudity_model_path
                else "640m"
            ),
            detections=detections,
        )


def censor_image(
    data: bytes, *, min_score: float = 0.5, classes: list[NudityClass] | None = None
) -> CensoredImage:
    ensure_upload_size(data)
    selected = list(DEFAULT_CENSOR_CLASSES) if classes is None else classes
    with _processing_slot():
        decoded = decode_image(data)
        detections = _detect(decoded.image, min_score, selected)
        image = decoded.image.convert("RGBA" if decoded.had_alpha else "RGB")
        draw = ImageDraw.Draw(image)
        fill = (0, 0, 0, 255) if decoded.had_alpha else (0, 0, 0)
        for detection in detections:
            x, y, width, height = detection.box
            draw.rectangle((x, y, x + width - 1, y + height - 1), fill=fill)
        return CensoredImage(
            content=encode_image(image, decoded.source_format),
            output_format=decoded.source_format,
            width=image.width,
            height=image.height,
            count=len(detections),
        )
