from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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
    ImageAgeAnalysis,
    ImageAgeEstimationResponse,
    PersonAgeAnalysis,
    PersonAgeEstimation,
    SkipReason,
)
from .provider import (
    AGE_BATCH_SIZE,
    ASSETS,
    MODEL_VERSION,
    AgeEstimate,
    DetectionBudgetExceeded,
    LocalAgeProvider,
    PersonCandidate,
)

_settings = get_settings()
_provider: LocalAgeProvider | None = None
_provider_lock = threading.Lock()
MAX_PERSONS = 32
logger = structlog.get_logger(__name__)
POLICY_VERSION = "yolov8x-mivolo-v2-age-estimation-v2"

_DECODE_SECONDS_PER_MEGAPIXEL = {
    ImageFormat.JPEG: 0.005,
    ImageFormat.PNG: 0.012,
    ImageFormat.WEBP: 0.018,
    ImageFormat.HEIF: 0.040,
}


class InferenceCancelled(Exception):
    """The caller disconnected while local inference was running."""


@dataclass(frozen=True)
class AgeImage:
    rgb: np.ndarray
    persons: list[PersonCandidate]
    eligible_indices: tuple[int, ...]
    policy: AgePolicy


def detection_duration_hint(image: PreparedImage) -> float:
    return 0.25 + _DECODE_SECONDS_PER_MEGAPIXEL[image.source_format] * image.pixels / 1e6


def batch_duration_hint(person_count: int) -> float:
    return 0.7 * person_count


def _get_provider() -> LocalAgeProvider:
    global _provider
    with _provider_lock:
        if _provider is None:
            directory = Path(_settings.age_model_dir) if _settings.age_model_dir else ASSETS
            _provider = LocalAgeProvider(directory)
        return _provider


@lru_cache
def runtime_policy() -> AgePolicy:
    path = _settings.age_estimation_config_path
    return AgePolicy.model_validate_json(Path(path).read_bytes()) if path else DEFAULT_POLICY


def validate_runtime() -> None:
    try:
        runtime_policy()
        _get_provider()
    except Exception as exc:
        raise RuntimeError(
            "Age estimation requires verified local models and a working runtime."
        ) from exc


def _check_deadline(deadline: float, cancellation_event: threading.Event | None) -> None:
    if cancellation_event is not None and cancellation_event.is_set():
        raise InferenceCancelled
    if monotonic() >= deadline:
        raise TimeoutError("Age estimation deadline exceeded")


@contextmanager
def _inference_errors() -> Iterator[None]:
    try:
        yield
    except (CapabilityError, InferenceCancelled):
        raise
    except DetectionBudgetExceeded:
        raise CapabilityError(
            "age_estimation_limit_exceeded", "The image contains too many objects to process.", 422
        ) from None
    except TimeoutError:
        raise CapabilityError(
            "image_processing_timeout", "Age estimation exceeded the processing deadline.", 504
        ) from None
    except MemoryError:
        raise CapabilityError(
            "resource_busy", "Insufficient memory to process the photo.", 503
        ) from None
    except Exception:
        raise CapabilityError("age_inference_failed", "Age estimation failed.", 500) from None


def _available_provider() -> LocalAgeProvider:
    try:
        return _get_provider()
    except Exception:
        raise CapabilityError("age_unavailable", "Local age models are unavailable.", 503) from None


def prepare_age_image(
    data: bytes | PreparedImage,
    *,
    policy: AgePolicy | None = None,
    deadline: float = math.inf,
    cancellation_event: threading.Event | None = None,
) -> AgeImage:
    policy = policy or runtime_policy()
    with _inference_errors():
        _check_deadline(deadline, cancellation_event)
        started = monotonic()
        decoded = decode_image(data, allowed=AGE_PHOTO_FORMATS)
        try:
            rgb_image = (
                flatten_alpha(decoded.image, "#FFFFFF") if decoded.had_alpha else decoded.image
            )
            if rgb_image.mode.startswith("I;16"):
                samples = np.asarray(rgb_image, dtype=np.uint32)
                rgb_image = Image.fromarray(((samples + 128) // 257).astype(np.uint8))
            # Own the retained pixels so all decoder/Pillow buffers can be released here.
            rgb = np.array(rgb_image.convert("RGB") if rgb_image.mode != "RGB" else rgb_image)
        finally:
            decoded.image.close()
        _check_deadline(deadline, cancellation_event)
        logger.info(
            "age_estimation.stage.completed",
            stage="decode",
            duration_ms=round((monotonic() - started) * 1000),
            pixels=rgb.shape[0] * rgb.shape[1],
        )
        scan_started = monotonic()
        scan = _available_provider().scan(
            rgb, min_score=policy.min_detection_score, deadline=deadline
        )
        _check_deadline(deadline, cancellation_event)
        height, width = rgb.shape[:2]
        indices = tuple(
            index
            for index, person in enumerate(scan.persons)
            if person.eligible(width, height, policy)
        )
        if len(indices) > MAX_PERSONS:
            raise CapabilityError(
                "age_estimation_limit_exceeded",
                "The image contains too many people to process.",
                422,
            )
        logger.info(
            "age_estimation.stage.completed",
            stage="person_detection",
            duration_ms=round((monotonic() - scan_started) * 1000),
            candidates=len(scan.persons),
            eligible=len(indices),
        )
        return AgeImage(rgb, scan.persons, indices, policy)


def estimate_age_batch(
    image: AgeImage,
    indices: Sequence[int],
    *,
    deadline: float = math.inf,
    cancellation_event: threading.Event | None = None,
) -> list[AgeEstimate | None]:
    with _inference_errors():
        _check_deadline(deadline, cancellation_event)
        started = monotonic()
        estimates = _available_provider().estimate_batch(
            image.rgb, [image.persons[index] for index in indices]
        )
        _check_deadline(deadline, cancellation_event)
        if len(estimates) != len(indices) or any(
            estimate is not None
            and (not math.isfinite(estimate.age) or not 0 <= estimate.age <= 122)
            for estimate in estimates
        ):
            raise ValueError("Invalid model age estimates")
        logger.info(
            "age_estimation.stage.completed",
            stage="age_estimation",
            duration_ms=round((monotonic() - started) * 1000),
            candidates=len(indices),
            evaluated=sum(estimate is not None for estimate in estimates),
        )
        return estimates


def finish_age_analysis(
    image: AgeImage, estimates: Sequence[AgeEstimate | None]
) -> ImageAgeAnalysis:
    persons = []
    for index, (person, estimate) in enumerate(zip(image.persons, estimates, strict=True)):
        skip_reason = None
        if estimate is None:
            skip_reason = SkipReason.NO_CROP if index in image.eligible_indices else SkipReason.AREA
        persons.append(
            PersonAgeAnalysis(
                face_box=person.face_box,
                body_box=person.body_box,
                face_score=person.face_score,
                body_score=person.body_score,
                estimated_age=estimate.age if estimate is not None else None,
                inference_mode=estimate.mode if estimate is not None else None,
                skip_reason=skip_reason,
            )
        )
    evaluated = sum(person.estimated_age is not None for person in persons)
    policy_digest = hashlib.sha256(
        json.dumps(image.policy.model_dump(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:12]
    logger.info(
        "age_estimation.completed",
        model_version=MODEL_VERSION,
        policy_version=f"{POLICY_VERSION}-{policy_digest}",
        evaluated=evaluated,
        skipped=len(persons) - evaluated,
    )
    height, width = image.rgb.shape[:2]
    return ImageAgeAnalysis(
        width=width,
        height=height,
        evaluated_person_count=evaluated,
        skipped_person_count=len(persons) - evaluated,
        persons=persons,
        model_version=MODEL_VERSION,
        policy_version=f"{POLICY_VERSION}-{policy_digest}",
    )


def analyze_image(
    data: bytes | PreparedImage,
    *,
    policy: AgePolicy | None = None,
    deadline: float = math.inf,
    cancellation_event: threading.Event | None = None,
) -> ImageAgeAnalysis:
    deadline = min(deadline, monotonic() + _settings.image_request_timeout_seconds)
    image = prepare_age_image(
        data, policy=policy, deadline=deadline, cancellation_event=cancellation_event
    )
    estimates: list[AgeEstimate | None] = [None] * len(image.persons)
    for offset in range(0, len(image.eligible_indices), AGE_BATCH_SIZE):
        indices = image.eligible_indices[offset : offset + AGE_BATCH_SIZE]
        batch = estimate_age_batch(
            image, indices, deadline=deadline, cancellation_event=cancellation_event
        )
        for index, estimate in zip(indices, batch, strict=True):
            estimates[index] = estimate
    return finish_age_analysis(image, estimates)


def age_response(analysis: ImageAgeAnalysis) -> ImageAgeEstimationResponse:
    people = []
    for person in analysis.persons:
        box = person.body_box if person.body_box is not None else person.face_box
        if box is None:
            raise CapabilityError("age_inference_failed", "Age estimation failed.", 500)
        x, y, width, height = box
        people.append(
            PersonAgeEstimation(
                bounding_box=(
                    x / analysis.width,
                    y / analysis.height,
                    width / analysis.width,
                    height / analysis.height,
                ),
                estimated_age_years=person.estimated_age,
            )
        )
    return ImageAgeEstimationResponse(people=people)


def estimate_image_ages(
    data: bytes | PreparedImage,
    *,
    policy: AgePolicy | None = None,
    deadline: float = math.inf,
    cancellation_event: threading.Event | None = None,
) -> ImageAgeEstimationResponse:
    return age_response(
        analyze_image(data, policy=policy, deadline=deadline, cancellation_event=cancellation_event)
    )
