from __future__ import annotations

import hashlib
import math
import threading
from functools import lru_cache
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
    DEFAULT_POLICY,
    AgePolicy,
    FaceScreeningResult,
    MinorDetectionReason,
    MinorDetectionResponse,
    ScreeningDecision,
)
from .provider import (
    ASSETS,
    MODEL_VERSION,
    FaceScan,
    LocalAgeProvider,
    quality_reasons,
)

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
MAX_FACES = 32
logger = structlog.get_logger(__name__)
POLICY_VERSION = "yolov8x-mivolo-v2-face-body-screening-v1"

_DECODE_SECONDS_PER_MEGAPIXEL = {
    ImageFormat.JPEG: 0.005,
    ImageFormat.PNG: 0.012,
    ImageFormat.WEBP: 0.018,
    ImageFormat.HEIF: 0.040,
}


def screening_duration_hint(image: PreparedImage) -> float:
    decode_seconds = _DECODE_SECONDS_PER_MEGAPIXEL[image.source_format] * image.pixels / 1e6
    # The initial estimate includes one age inference. Candidate count is only known after scanning.
    return 1.0 + decode_seconds


def _get_provider() -> LocalAgeProvider:
    global _provider
    with _provider_lock:
        if _provider is None:
            directory = Path(_settings.age_model_dir) if _settings.age_model_dir else ASSETS
            candidate = LocalAgeProvider(directory)
            _provider = candidate
        return _provider


@lru_cache
def runtime_policy() -> AgePolicy:
    path = _settings.minor_detection_policy_path
    return AgePolicy.model_validate_json(Path(path).read_bytes()) if path else DEFAULT_POLICY


def validate_runtime() -> None:
    try:
        runtime_policy()
        _get_provider()
    except Exception as exc:
        raise RuntimeError(
            "Age detection requires verified local models and a working runtime."
        ) from exc


def screen_image(
    data: bytes | PreparedImage, *, policy: AgePolicy | None = None, deadline: float = math.inf
) -> MinorDetectionResponse:
    policy = policy or runtime_policy()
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
                min_score=policy.min_detection_score,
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
                    box=face.box,
                    body_box=face.body_box,
                    detection_score=face.score,
                    reasons=issues,
                    estimated_age=age,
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
    if scan.unassessed_person_count:
        reasons.append(MinorDetectionReason.UNASSESSED_PERSON)
    complete = not reasons and all(face.estimated_age is not None for face in faces)
    if not faces:
        reasons.append(MinorDetectionReason.NO_ASSESSABLE_FACE)
    suspected = any(
        face.estimated_age is not None and face.estimated_age < policy.suspected_below
        for face in faces
    )
    adult = (
        complete and bool(faces) and all(face.estimated_age >= policy.adult_from for face in faces)
    )
    decision = ScreeningDecision.INCONCLUSIVE
    if suspected:
        decision = ScreeningDecision.MINOR_SUSPECTED
    elif adult:
        decision = ScreeningDecision.NO_MINOR_DETECTED
    else:
        reasons.extend(reason for face in faces for reason in face.reasons)
        if any(
            face.estimated_age is not None
            and policy.suspected_below <= face.estimated_age < policy.adult_from
            for face in faces
        ):
            reasons.append(MinorDetectionReason.AGE_UNCERTAIN)
        if scan.reasons:
            reasons.append(MinorDetectionReason.PARTIAL_COVERAGE)
    policy_digest = hashlib.sha256(policy.model_dump_json().encode()).hexdigest()[:12]
    result = MinorDetectionResponse(
        decision=decision,
        width=decoded.image.width,
        height=decoded.image.height,
        suspected_below=policy.suspected_below,
        adult_from=policy.adult_from,
        face_count=len(faces),
        unassessed_person_count=scan.unassessed_person_count,
        analysis_complete=complete,
        reasons=list(dict.fromkeys(reasons)),
        faces=faces,
        model_version=MODEL_VERSION,
        policy_version=f"{POLICY_VERSION}-{policy_digest}",
    )
    # Preserve useful suspected evidence even if a later native stage could not finish.
    if suspected:
        return result
    if MinorDetectionReason.TIME_LIMIT in reasons:
        raise CapabilityError(
            "minor_detection_timeout",
            "Screening exceeded the processing deadline.",
            504,
            reason=MinorDetectionReason.TIME_LIMIT,
            diagnostics=result.model_dump(mode="json"),
        )
    if MinorDetectionReason.INFERENCE_FAILED in reasons:
        raise CapabilityError(
            "age_inference_failed",
            "Local age inference failed.",
            503,
            reason=MinorDetectionReason.INFERENCE_FAILED,
            diagnostics=result.model_dump(mode="json"),
        )
    return result
