from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import monotonic

import numpy as np

from sonakit.core.config import get_settings
from sonakit.core.errors import CapabilityError
from sonakit.media.images import (
    decode_image,
    ensure_upload_size,
    flatten_alpha,
    image_processing_semaphore,
)

from .models import AgeDetectionResponse, AgeFace, AgeReason, AgeStatus
from .provider import ASSETS, MODEL_VERSION, LocalAgeProvider, quality_reasons

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
age_processing_semaphore = threading.BoundedSemaphore(_settings.age_concurrency)
age_admission_deadline: ContextVar[float | None] = ContextVar(
    "age_admission_deadline", default=None
)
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


@contextmanager
def _processing_slot() -> Iterator[None]:
    deadline = age_admission_deadline.get()
    if deadline is None:
        deadline = monotonic() + _settings.age_queue_timeout_seconds
    if not age_processing_semaphore.acquire(timeout=max(0.0, deadline - monotonic())):
        raise CapabilityError("age_busy", "Age inference capacity is busy. Retry later.", 503)
    try:
        if not image_processing_semaphore.acquire(timeout=max(0.0, deadline - monotonic())):
            raise CapabilityError(
                "age_busy", "Image processing capacity is busy. Retry later.", 503
            )
        try:
            yield
        finally:
            image_processing_semaphore.release()
    finally:
        age_processing_semaphore.release()


def classify(age: float) -> tuple[AgeStatus, AgeReason]:
    # MiVOLO v2 regresses one age. It supplies no age probability or confidence interval.
    if not np.isfinite(age) or not 0 <= age <= 122:
        raise ValueError("Invalid MiVOLO v2 age estimate")
    if age < 16:
        return AgeStatus.MINOR_SUSPECTED, AgeReason.MINOR
    if age >= 25:
        return AgeStatus.NO_MINOR_DETECTED, AgeReason.ADULT
    return AgeStatus.UNKNOWN, AgeReason.BORDERLINE


def detect_image(data: bytes) -> AgeDetectionResponse:
    ensure_upload_size(data)
    with _processing_slot():
        decoded = decode_image(data)
        rgb = np.asarray(flatten_alpha(decoded.image, "#FFFFFF"))
        try:
            provider = _get_provider()
        except Exception:
            # Do not propagate backend messages into request logs or return empty detections.
            raise CapabilityError(
                "age_unavailable", "Local age models are unavailable.", 503
            ) from None
        deadline = monotonic() + _settings.age_processing_timeout_seconds
        try:
            scan = provider.scan(
                rgb,
                max_faces=_settings.age_max_faces,
                max_tiles=_settings.age_max_tiles,
                deadline=deadline,
            )
            reasons = list(scan.reasons)
            faces = []
            for face in scan.faces:
                issues = quality_reasons(rgb, face)
                result = AgeFace(
                    box=face.box,
                    detection_score=face.score,
                    status=AgeStatus.UNKNOWN,
                    reasons=issues,
                )
                if monotonic() >= deadline:
                    reasons.append(AgeReason.TIME_LIMIT)
                    result.reasons.append(AgeReason.TIME_LIMIT)
                elif not issues:
                    age = provider.estimate(rgb, face)
                    if monotonic() >= deadline:
                        reasons.append(AgeReason.TIME_LIMIT)
                        result.reasons = [AgeReason.TIME_LIMIT]
                    else:
                        status, reason = classify(age)
                        result = AgeFace(
                            box=face.box,
                            detection_score=face.score,
                            status=status,
                            reasons=[reason],
                            estimated_age=round(age, 2),
                        )
                faces.append(result)
        except Exception:
            raise CapabilityError(
                "age_inference_failed", "Local age inference failed.", 503
            ) from None
        complete = not reasons
        if not faces:
            reasons.append(AgeReason.NO_FACE)
        if any(face.status == AgeStatus.MINOR_SUSPECTED for face in faces):
            status = AgeStatus.MINOR_SUSPECTED
        elif not faces or not complete or any(face.status == AgeStatus.UNKNOWN for face in faces):
            status = AgeStatus.UNKNOWN
        else:
            status = AgeStatus.NO_MINOR_DETECTED
        return AgeDetectionResponse(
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
