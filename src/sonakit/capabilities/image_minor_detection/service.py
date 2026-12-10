from __future__ import annotations

import math
import threading
from pathlib import Path
from time import monotonic

import numpy as np
import structlog
from PIL import Image

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.media.images import (
    AGE_PHOTO_FORMATS,
    ImageFormat,
    PreparedImage,
    decode_image,
    flatten_alpha,
)

from .models import (
    AGE_THRESHOLD,
    DEFAULT_POLICY,
    AgePolicy,
    FaceScreeningResult,
    MinorDetectionDiagnostics,
    MinorDetectionReason,
    MinorDetectionResponse,
)
from .provider import (
    ASSETS,
    MODEL_VERSION,
    FaceScan,
    LocalAgeProvider,
    detection_tiles,
    quality_reasons,
)

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
MAX_FACES = 32
MAX_TILES = 20
logger = structlog.get_logger(__name__)
POLICY_VERSION = "mivolo-v2-face-only-heuristic-v2-minor18-quality64"

_DECODE_SECONDS_PER_MEGAPIXEL = {
    ImageFormat.JPEG: 0.005,
    ImageFormat.PNG: 0.012,
    ImageFormat.WEBP: 0.018,
    ImageFormat.HEIF: 0.040,
}


def screening_duration_hint(image: PreparedImage) -> float:
    width, height = image.size
    tiles, _ = detection_tiles(width, height, MAX_TILES)
    decode_seconds = _DECODE_SECONDS_PER_MEGAPIXEL[image.source_format] * image.pixels / 1e6
    # The initial estimate includes one age inference. Candidate count is only known after scanning.
    return 0.32 + 0.08 * len(tiles) + decode_seconds


def _get_provider() -> LocalAgeProvider:
    global _provider
    with _provider_lock:
        if _provider is None:
            directory = Path(_settings.age_model_dir) if _settings.age_model_dir else ASSETS
            candidate = LocalAgeProvider(directory)
            _provider = candidate
        return _provider


def validate_runtime() -> None:
    try:
        _get_provider()
    except Exception as exc:
        raise RuntimeError(
            "Age detection requires verified local models and a working runtime."
        ) from exc


def screen_image(
    data: bytes | PreparedImage, *, policy: AgePolicy = DEFAULT_POLICY, deadline: float = math.inf
) -> MinorDetectionResponse:
    started = monotonic()
    deadline = min(deadline, started + _settings.image_request_timeout_seconds)
    try:
        decoded = decode_image(data, allowed=AGE_PHOTO_FORMATS)
    except MemoryError:
        raise CapabilityError("age_busy", "Insufficient memory to decode the photo.", 503) from None
    logger.info(
        "screen.stage.completed",
        stage="decode",
        queue_ms=0,
        format=decoded.source_format,
        pixels=decoded.image.width * decoded.image.height,
        duration_ms=round((monotonic() - started) * 1000),
    )
    rgb = None
    if monotonic() < deadline:
        try:
            rgb_image = (
                flatten_alpha(decoded.image, "#FFFFFF") if decoded.had_alpha else decoded.image
            )
            if rgb_image.mode.startswith("I;16"):
                # Pillow clips 16-bit grayscale values above 255 in its generic RGB conversion.
                samples = np.asarray(rgb_image, dtype=np.uint32)
                rgb_image = Image.fromarray(((samples + 128) // 257).astype(np.uint8))
            rgb = np.asarray(rgb_image.convert("RGB") if rgb_image.mode != "RGB" else rgb_image)
        except MemoryError:
            raise CapabilityError(
                "age_busy", "Insufficient memory to normalize the photo.", 503
            ) from None
    provider = None
    if monotonic() < deadline:
        try:
            provider = _get_provider()
        except Exception:
            raise CapabilityError(
                "age_unavailable", "Local age models are unavailable.", 503
            ) from None
    try:
        scan = FaceScan([], [MinorDetectionReason.TIME_LIMIT])
        if provider is not None and rgb is not None and monotonic() < deadline:
            scan_started = monotonic()
            scan = provider.scan(
                rgb,
                max_faces=MAX_FACES,
                max_tiles=MAX_TILES,
                deadline=deadline,
            )
            logger.info(
                "screen.stage.completed",
                stage="face_detection",
                queue_ms=round(scan.detector_wait_seconds * 1000),
                duration_ms=round(
                    max(0.0, monotonic() - scan_started - scan.detector_wait_seconds) * 1000
                ),
                candidates=len(scan.faces),
            )
        reasons = list(scan.reasons)
        if monotonic() >= deadline:
            reasons.append(MinorDetectionReason.TIME_LIMIT)
        faces = []
        estimate_seconds = 0.0
        attempted = 0
        for face in scan.faces:
            issues = (
                quality_reasons(rgb, face, policy)
                if rgb is not None and monotonic() < deadline
                else []
            )
            age = None
            if monotonic() >= deadline:
                reasons.append(MinorDetectionReason.TIME_LIMIT)
                issues.append(MinorDetectionReason.TIME_LIMIT)
            elif not issues and provider is not None and rgb is not None:
                estimate_started = monotonic()
                attempted += 1
                try:
                    age = provider.estimate(rgb, face)
                    if not math.isfinite(age) or not 0 <= age <= 122:
                        raise ValueError("Invalid model age estimate.")
                except Exception:
                    age = None
                    reasons.append(MinorDetectionReason.INFERENCE_FAILED)
                    issues.append(MinorDetectionReason.INFERENCE_FAILED)
                estimate_seconds += monotonic() - estimate_started
                if monotonic() >= deadline:
                    reasons.append(MinorDetectionReason.TIME_LIMIT)
                    issues.append(MinorDetectionReason.TIME_LIMIT)
                    age = None
            faces.append(
                FaceScreeningResult(
                    box=face.box, detection_score=face.score, reasons=issues, estimated_age=age
                )
            )
        logger.info(
            "screen.stage.completed",
            stage="age_estimation",
            queue_ms=0,
            duration_ms=round(estimate_seconds * 1000),
            candidates=len(scan.faces),
            attempted=attempted,
        )
    except Exception:
        raise CapabilityError("age_inference_failed", "Local age inference failed.", 503) from None
    complete = not reasons and all(face.estimated_age is not None for face in faces)
    if not faces:
        reasons.append(MinorDetectionReason.NO_FACE)
    diagnostics = MinorDetectionDiagnostics(
        width=decoded.image.width,
        height=decoded.image.height,
        face_count=len(faces),
        analysis_complete=complete,
        reasons=list(dict.fromkeys(reasons)),
        faces=faces,
        model_version=MODEL_VERSION,
        policy_version=POLICY_VERSION,
    )
    suspected = any(
        face.estimated_age is not None and face.estimated_age < AGE_THRESHOLD for face in faces
    )
    fields = diagnostics.model_dump(mode="json")
    if suspected or (complete and faces):
        return MinorDetectionResponse(**fields, has_suspected_minor=suspected)
    if MinorDetectionReason.TIME_LIMIT in reasons:
        raise CapabilityError(
            "minor_detection_timeout",
            "Screening exceeded the processing deadline.",
            504,
            reason=MinorDetectionReason.TIME_LIMIT,
            diagnostics=fields,
        )
    if MinorDetectionReason.INFERENCE_FAILED in reasons:
        raise CapabilityError(
            "age_inference_failed",
            "Local age inference failed.",
            503,
            reason=MinorDetectionReason.INFERENCE_FAILED,
            diagnostics=fields,
        )
    if reasons and reasons[0] != MinorDetectionReason.NO_FACE:
        raise CapabilityError(
            "minor_detection_coverage",
            "Screening exceeded a coverage or face limit.",
            503,
            reason=reasons[0],
            diagnostics=fields,
        )
    if not faces:
        raise CapabilityError(
            "minor_detection_no_face",
            "No face was available for screening.",
            422,
            diagnostics=fields,
        )
    raise CapabilityError(
        "minor_detection_face_quality",
        "At least one detected face could not be assessed.",
        422,
        diagnostics=fields,
    )
