from __future__ import annotations

import hashlib
import json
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
    MinorDetectionResponse,
    PersonScreeningResult,
    SkipReason,
)
from .provider import (
    ASSETS,
    MODEL_VERSION,
    DetectionBudgetExceeded,
    LocalAgeProvider,
)

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
MAX_PERSONS = 32
logger = structlog.get_logger(__name__)
POLICY_VERSION = "yolov8x-mivolo-v2-person-screening-v2"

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
    age_threshold = _settings.minor_age_threshold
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

    def check_deadline():
        if monotonic() >= deadline:
            raise TimeoutError("Screening deadline exceeded")

    try:
        check_deadline()
        rgb_image = flatten_alpha(decoded.image, "#FFFFFF") if decoded.had_alpha else decoded.image
        if rgb_image.mode.startswith("I;16"):
            samples = np.asarray(rgb_image, dtype=np.uint32)
            rgb_image = Image.fromarray(((samples + 128) // 257).astype(np.uint8))
        rgb = np.asarray(rgb_image.convert("RGB") if rgb_image.mode != "RGB" else rgb_image)
        check_deadline()
    except MemoryError:
        raise CapabilityError(
            "age_busy", "Insufficient memory to normalize the photo.", 503
        ) from None
    except TimeoutError:
        raise CapabilityError(
            "minor_detection_timeout", "Screening exceeded the processing deadline.", 504
        ) from None
    try:
        provider = _get_provider()
    except Exception:
        raise CapabilityError("age_unavailable", "Local age models are unavailable.", 503) from None
    try:
        check_deadline()
        scan_started = monotonic()
        scan = provider.scan(rgb, min_score=policy.min_detection_score, deadline=deadline)
        check_deadline()
        logger.info(
            "screen.stage.completed",
            stage="person_detection",
            queue_ms=0,
            duration_ms=round((monotonic() - scan_started) * 1000),
            candidates=len(scan.persons),
        )
        width, height = decoded.image.size
        eligible = [person.eligible(width, height, policy) for person in scan.persons]
        if sum(eligible) > MAX_PERSONS:
            raise CapabilityError(
                "resource_busy",
                "Too many eligible people for one screening.",
                503,
                reason="person_budget_exceeded",
                retry_after=1,
            )
        persons = []
        estimate_started = monotonic()
        for person, participates in zip(scan.persons, eligible, strict=True):
            check_deadline()
            estimate = None
            skip_reason = SkipReason.AREA
            if participates:
                estimate = provider.estimate(rgb, person)
                check_deadline()
                skip_reason = SkipReason.NO_CROP if estimate is None else None
                if estimate is not None and (
                    not math.isfinite(estimate.age) or not 0 <= estimate.age <= 122
                ):
                    raise ValueError("Invalid model age estimate")
            persons.append(
                PersonScreeningResult(
                    face_box=person.face_box,
                    body_box=person.body_box,
                    face_score=person.face_score,
                    body_score=person.body_score,
                    estimated_age=estimate.age if estimate is not None else None,
                    inference_mode=estimate.mode if estimate is not None else None,
                    skip_reason=skip_reason,
                )
            )
        check_deadline()
        evaluated = sum(person.estimated_age is not None for person in persons)
        logger.info(
            "screen.stage.completed",
            stage="age_estimation",
            queue_ms=0,
            duration_ms=round((monotonic() - estimate_started) * 1000),
            candidates=len(persons),
            evaluated=evaluated,
            skipped=len(persons) - evaluated,
        )
    except CapabilityError:
        raise
    except DetectionBudgetExceeded:
        raise CapabilityError(
            "resource_busy",
            "Too many detected objects for one screening.",
            503,
            reason="detection_budget_exceeded",
            retry_after=1,
        ) from None
    except TimeoutError:
        raise CapabilityError(
            "minor_detection_timeout", "Screening exceeded the processing deadline.", 504
        ) from None
    except Exception:
        raise CapabilityError("age_inference_failed", "Local age inference failed.", 503) from None
    policy_digest = hashlib.sha256(
        json.dumps(
            {"detection": policy.model_dump(), "age_threshold": age_threshold},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:12]
    return MinorDetectionResponse(
        has_suspected_minor=any(
            person.estimated_age is not None and person.estimated_age < age_threshold
            for person in persons
        ),
        width=width,
        age_threshold=age_threshold,
        height=height,
        evaluated_person_count=evaluated,
        skipped_person_count=len(persons) - evaluated,
        persons=persons,
        model_version=MODEL_VERSION,
        policy_version=f"{POLICY_VERSION}-{policy_digest}",
    )
