from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sonakit.core.openapi import ErrorResponse


class AgePolicy(BaseModel):
    """Thresholds shared by production inference and offline calibration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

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
        if self.min_nose_drop > self.max_nose_drop or self.min_mean_luma > self.max_mean_luma:
            raise ValueError("Quality threshold ranges must be ordered.")
        return self


DEFAULT_POLICY = AgePolicy()
AGE_THRESHOLD = 18.0


class MinorDetectionReason(StrEnum):
    NO_FACE = "no_face_detected"
    LOW_SCORE = "face_confidence_low"
    SMALL = "face_too_small"
    CLIPPED = "face_cut_off"
    BLUR = "face_blurred"
    LIGHT = "poor_lighting"
    POSE = "pose_or_landmarks_unreliable"
    FACE_LIMIT = "face_limit_exceeded"
    DETECTION_LIMIT = "detection_budget_exceeded"
    TIME_LIMIT = "processing_budget_exceeded"
    INFERENCE_FAILED = "age_inference_failed"


Pixel = Annotated[int, Field(ge=0)]
Side = Annotated[int, Field(gt=0)]


class FaceScreeningResult(BaseModel):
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


class MinorDetectionDiagnostics(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    age_threshold: Literal[18] = 18
    face_count: int = Field(ge=0, description="Returned faces, capped by the processing limit.")
    analysis_complete: bool = Field(
        description="The planned full-scale scan and all detected-face assessments completed."
    )
    coverage: Literal["detected_faces_only"] = Field(
        default="detected_faces_only",
        description="Screening coverage is limited to detected faces.",
    )
    inference_mode: Literal["face_only"] = "face_only"
    reasons: list[MinorDetectionReason]
    faces: list[FaceScreeningResult]
    model_version: str
    policy_version: str
    policy_calibrated: Literal[False] = False


class MinorDetectionResponse(MinorDetectionDiagnostics):
    has_suspected_minor: bool = Field(
        description=(
            "True when any eligible face has an estimate below 18. False requires complete "
            "analysis, at least one assessed face, and all estimates at or above 18."
        )
    )


class MinorDetectionErrorResponse(ErrorResponse):
    diagnostics: MinorDetectionDiagnostics | None = None
