from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class AgeStatus(StrEnum):
    MINOR_SUSPECTED = "minor_suspected"
    NO_MINOR_DETECTED = "no_minor_detected"
    UNKNOWN = "unknown"


class AgeReason(StrEnum):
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


class AgeFace(BaseModel):
    box: tuple[Pixel, Pixel, Side, Side] = Field(
        description="[x, y, width, height] in EXIF-oriented original-image pixels."
    )
    detection_score: float = Field(ge=0, le=1, description="Face detection confidence only.")
    status: AgeStatus
    reasons: list[AgeReason]
    estimated_age: float | None = Field(
        default=None,
        ge=0,
        le=122,
        description="MiVOLO v2 age regression; not actual age or a calibrated minor probability.",
    )


class AgeDetectionResponse(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    status: AgeStatus
    age_threshold: Literal[18] = 18
    face_count: int = Field(ge=0, description="Returned faces, capped by the processing limit.")
    analysis_complete: bool = Field(
        description="All scheduled work completed; does not guarantee all people were detected."
    )
    coverage: Literal["detected_faces_only"] = "detected_faces_only"
    inference_mode: Literal["face_only"] = "face_only"
    reasons: list[AgeReason]
    faces: list[AgeFace]
    model_version: str
    policy_version: str
    policy_calibrated: Literal[False] = False
