from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from nudenet import NudeDetector
from onnxruntime import InferenceSession, SessionOptions
from PIL import Image, ImageDraw

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.media.images import (
    ImageFormat,
    PreparedImage,
    decode_image,
    encode_image,
    flatten_alpha,
)

from .models import DEFAULT_CENSOR_CLASSES, Detection, DetectionResponse, NudityClass

_settings = get_settings()
_DEFAULT_MODEL_PATH = Path(__file__).parent / "assets" / "640m.onnx"
_INFERENCE_RESOLUTION = 640
_detector: NudeDetector | None = None
_detector_lock = threading.Lock()


class _CpuNudeDetector(NudeDetector):
    def __init__(self, model_path: str, inference_resolution: int) -> None:
        # The pinned NudeDetector.detect uses these instance attributes. A single-threaded
        # ONNX CPU session lets the shared scheduler bound simultaneous native work.
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.onnx_session = InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_width = inference_resolution
        self.input_height = inference_resolution
        self.input_name = self.onnx_session.get_inputs()[0].name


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
            candidate = _CpuNudeDetector(
                model_path=str(model_path),
                inference_resolution=_INFERENCE_RESOLUTION,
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
    data: bytes | PreparedImage, *, min_score: float = 0.5, classes: list[NudityClass] | None = None
) -> DetectionResponse:
    decoded = decode_image(data)
    detections = _detect(decoded.image, min_score, classes)
    return DetectionResponse(
        width=decoded.image.width,
        height=decoded.image.height,
        count=len(detections),
        model=(f"custom-{_INFERENCE_RESOLUTION}" if _settings.nudity_model_path else "640m"),
        detections=detections,
    )


def censor_image(
    data: bytes | PreparedImage, *, min_score: float = 0.5, classes: list[NudityClass] | None = None
) -> CensoredImage:
    selected = list(DEFAULT_CENSOR_CLASSES) if classes is None else classes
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
