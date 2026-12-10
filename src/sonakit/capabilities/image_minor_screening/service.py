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
from sonakit.media.images import AGE_PHOTO_FORMATS, PreparedImage, decode_image, flatten_alpha

from .models import (
    DEFAULT_POLICY,
    AgePolicy,
    FaceScreeningResult,
    MinorScreeningReason,
    MinorScreeningResponse,
    MinorScreeningStatus,
)
from .provider import ASSETS, MODEL_VERSION, FaceScan, LocalAgeProvider, quality_reasons

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
MAX_FACES = 32
MAX_TILES = 20
logger = structlog.get_logger(__name__)
POLICY_VERSION = "mivolo-v2-face-only-heuristic-v1-minor16-adult25-quality64"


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


def classify(
    age: float, policy: AgePolicy = DEFAULT_POLICY
) -> tuple[MinorScreeningStatus, MinorScreeningReason]:
    # MiVOLO v2 regresses one age. It supplies no age probability or confidence interval.
    if not np.isfinite(age) or not 0 <= age <= 122:
        raise ValueError("Invalid MiVOLO v2 age estimate")
    if age < policy.minor_below:
        return MinorScreeningStatus.MINOR_SUSPECTED, MinorScreeningReason.MINOR
    if age >= policy.adult_from:
        return MinorScreeningStatus.NO_MINOR_DETECTED, MinorScreeningReason.ADULT
    return MinorScreeningStatus.UNKNOWN, MinorScreeningReason.BORDERLINE


def screen_image(
    data: bytes | PreparedImage, *, policy: AgePolicy = DEFAULT_POLICY, deadline: float = math.inf
) -> MinorScreeningResponse:
    started = monotonic()
    deadline = min(deadline, started + _settings.image_request_timeout_seconds)
    try:
        decoded = decode_image(data, allowed=AGE_PHOTO_FORMATS)
    except MemoryError:
        raise CapabilityError("age_busy", "Insufficient memory to decode the photo.", 503) from None
    logger.info(
        "age.image.decoded",
        source_format=decoded.source_format,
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
        scan = FaceScan([], [MinorScreeningReason.TIME_LIMIT])
        if provider is not None and rgb is not None and monotonic() < deadline:
            scan = provider.scan(
                rgb,
                max_faces=MAX_FACES,
                max_tiles=MAX_TILES,
                deadline=deadline,
            )
        reasons = list(scan.reasons)
        if monotonic() >= deadline:
            reasons.append(MinorScreeningReason.TIME_LIMIT)
        faces = []
        for face in scan.faces:
            issues = (
                quality_reasons(rgb, face, policy)
                if rgb is not None and monotonic() < deadline
                else []
            )
            result = FaceScreeningResult(
                box=face.box,
                detection_score=face.score,
                status=MinorScreeningStatus.UNKNOWN,
                reasons=issues,
            )
            if monotonic() >= deadline:
                reasons.append(MinorScreeningReason.TIME_LIMIT)
                result.reasons.append(MinorScreeningReason.TIME_LIMIT)
            elif not issues and provider is not None and rgb is not None:
                age = provider.estimate(rgb, face)
                if monotonic() >= deadline:
                    reasons.append(MinorScreeningReason.TIME_LIMIT)
                    result.reasons = [MinorScreeningReason.TIME_LIMIT]
                else:
                    status, reason = classify(age, policy)
                    result = FaceScreeningResult(
                        box=face.box,
                        detection_score=face.score,
                        status=status,
                        reasons=[reason],
                        estimated_age=round(age, 2),
                    )
            faces.append(result)
    except Exception:
        raise CapabilityError("age_inference_failed", "Local age inference failed.", 503) from None
    complete = not reasons
    if not faces:
        reasons.append(MinorScreeningReason.NO_FACE)
    if any(face.status == MinorScreeningStatus.MINOR_SUSPECTED for face in faces):
        status = MinorScreeningStatus.MINOR_SUSPECTED
    elif (
        not faces
        or not complete
        or any(face.status == MinorScreeningStatus.UNKNOWN for face in faces)
    ):
        status = MinorScreeningStatus.UNKNOWN
    else:
        status = MinorScreeningStatus.NO_MINOR_DETECTED
    return MinorScreeningResponse(
        width=decoded.image.width,
        height=decoded.image.height,
        status=status,
        face_count=len(faces),
        analysis_complete=complete,
        reasons=list(dict.fromkeys(reasons)),
        faces=faces,
        model_version=MODEL_VERSION,
        policy_version=POLICY_VERSION,
    )
