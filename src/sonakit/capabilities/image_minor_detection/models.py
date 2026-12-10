from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sonakit.core.openapi import ErrorResponse


class AgePolicy(BaseModel):
    """Thresholds shared by production inference and offline calibration."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, validate_default=True
    )

    min_detection_score: float = Field(default=0.4, ge=0.1, le=1)
    min_face_side: int = Field(default=32, ge=1)
    min_sharpness: float = Field(default=30, ge=0)
    min_mean_luma: float = Field(default=25, ge=0, le=255)
    max_mean_luma: float = Field(default=230, ge=0, le=255)
    max_clipped_luma_fraction: float = Field(default=0.5, ge=0, le=1)
    suspected_below: float = Field(default=18, gt=0, le=18)
    adult_from: float = Field(default=18, ge=18, le=122)

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.min_mean_luma > self.max_mean_luma:
            raise ValueError("Quality threshold ranges must be ordered.")
        if self.suspected_below > self.adult_from:
            raise ValueError("Screening thresholds must be ordered.")
        return self


DEFAULT_POLICY = AgePolicy()
AGE_THRESHOLD = 18.0


class MinorDetectionReason(StrEnum):
    NO_ASSESSABLE_FACE = "no_assessable_person"
    SMALL = "face_too_small"
    BLUR = "face_blurred"
    LIGHT = "poor_lighting"
    AGE_UNCERTAIN = "age_uncertain"
    PARTIAL_COVERAGE = "partial_coverage"
    UNASSESSED_PERSON = "person_without_assessable_face"
    FACE_LIMIT = "face_limit_exceeded"
    DETECTION_LIMIT = "detection_budget_exceeded"
    TIME_LIMIT = "processing_budget_exceeded"
    INFERENCE_FAILED = "age_inference_failed"


class ScreeningDecision(StrEnum):
    MINOR_SUSPECTED = "minor_suspected"
    NO_MINOR_DETECTED = "no_minor_detected"
    INCONCLUSIVE = "inconclusive"


Pixel = Annotated[int, Field(ge=0)]
Side = Annotated[int, Field(gt=0)]


class FaceScreeningResult(BaseModel):
    body_box: tuple[Pixel, Pixel, Side, Side] | None = None
    box: tuple[Pixel, Pixel, Side, Side] = Field(
        description="[x, y, width, height] in orientation-corrected original-image pixels."
    )
    detection_score: float = Field(ge=0, le=1, description="Face detection confidence only.")
    reasons: list[MinorDetectionReason]
    estimated_age: float | None = Field(
        default=None,
        ge=0,
        le=122,
        description="MiVOLO v2 age regression; not actual age or a calibrated minor probability.",
    )


class MinorDetectionResponse(BaseModel):
    decision: ScreeningDecision
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    age_threshold: Literal[18] = 18
    suspected_below: float
    adult_from: float
    face_count: int = Field(ge=0, description="Returned faces, capped by the processing limit.")
    analysis_complete: bool = Field(
        description="Detection and assessment of every detected person completed."
    )
    coverage: Literal["detected_faces_and_persons"] = "detected_faces_and_persons"
    unassessed_person_count: int = Field(default=0, ge=0)
    inference_mode: Literal["face_body"] = "face_body"
    reasons: list[MinorDetectionReason]
    faces: list[FaceScreeningResult]
    model_version: str
    policy_version: str
    policy_calibrated: Literal[False] = False


class MinorDetectionErrorResponse(ErrorResponse):
    diagnostics: MinorDetectionResponse | None = None
