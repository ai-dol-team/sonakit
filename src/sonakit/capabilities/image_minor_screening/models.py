from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgePolicy(BaseModel):
    """Thresholds shared by production inference and offline calibration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    minor_below: float = Field(default=16, gt=0, le=18)
    adult_from: float = Field(default=25, ge=18, le=122)
    min_detection_score: float = Field(default=0.8, ge=0.6, le=1)
    min_face_side: int = Field(default=64, ge=1)
    min_eye_distance: float = Field(default=20, gt=0)
    max_roll_degrees: float = Field(default=25, ge=0, le=90)
    max_nose_offset: float = Field(default=0.35, ge=0)
    min_nose_drop: float = Field(default=0.15, ge=0)
    max_nose_drop: float = Field(default=1.1, ge=0)
    min_sharpness: float = Field(default=30, ge=0)
    min_mean_luma: float = Field(default=25, ge=0, le=255)
    max_mean_luma: float = Field(default=230, ge=0, le=255)
    max_clipped_luma_fraction: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.minor_below >= self.adult_from:
            raise ValueError("The age policy must have a gray zone.")
        if self.min_nose_drop > self.max_nose_drop or self.min_mean_luma > self.max_mean_luma:
            raise ValueError("Quality threshold ranges must be ordered.")
        return self


DEFAULT_POLICY = AgePolicy()


class MinorScreeningStatus(StrEnum):
    MINOR_SUSPECTED = "minor_suspected"
    NO_MINOR_DETECTED = "no_minor_detected"
    UNKNOWN = "unknown"


class MinorScreeningReason(StrEnum):
    NO_FACE = "no_face_detected"
    LOW_SCORE = "face_confidence_low"
    SMALL = "face_too_small"
    CLIPPED = "face_cut_off"
    BLUR = "face_blurred"
    LIGHT = "poor_lighting"
    POSE = "pose_or_landmarks_unreliable"
    BORDERLINE = "age_uncertain"
    MINOR = "age_below_minor_policy"
    ADULT = "adult_policy_satisfied"
    FACE_LIMIT = "face_limit_exceeded"
    DETECTION_LIMIT = "detection_budget_exceeded"
    TIME_LIMIT = "processing_budget_exceeded"


Pixel = Annotated[int, Field(ge=0)]
Side = Annotated[int, Field(gt=0)]


class FaceScreeningResult(BaseModel):
    box: tuple[Pixel, Pixel, Side, Side] = Field(
        description="[x, y, width, height] in orientation-corrected original-image pixels."
    )
    detection_score: float = Field(ge=0, le=1, description="Face detection confidence only.")
    status: MinorScreeningStatus
    reasons: list[MinorScreeningReason]
    estimated_age: float | None = Field(
        default=None,
        ge=0,
        le=122,
        description="MiVOLO v2 age regression; not actual age or a calibrated minor probability.",
    )


class MinorScreeningResponse(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    status: MinorScreeningStatus
    age_threshold: Literal[18] = 18
    face_count: int = Field(ge=0, description="Returned faces, capped by the processing limit.")
    analysis_complete: bool = Field(
        description="Full resolution coverage and scheduled work completed within the budgets."
    )
    coverage: Literal["detected_faces_only"] = "detected_faces_only"
    inference_mode: Literal["face_only"] = "face_only"
    reasons: list[MinorScreeningReason]
    faces: list[FaceScreeningResult]
    model_version: str
    policy_version: str
    policy_calibrated: Literal[False] = False
