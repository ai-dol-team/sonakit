from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class AgePolicy(BaseModel):
    """Versioned detection scope; the age boundary is configured in Settings."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, validate_default=True
    )
    min_detection_score: float = Field(default=0.4, ge=0.1, le=1)
    min_face_area_ratio: float = Field(default=0.015, ge=0, le=1)
    min_person_area_ratio: float = Field(default=0.1, ge=0, le=1)


DEFAULT_POLICY = AgePolicy()


class InferenceMode(StrEnum):
    FACE_BODY = "face_body"
    FACE_ONLY = "face_only"
    BODY_ONLY = "body_only"


class SkipReason(StrEnum):
    AREA = "below_area_threshold"
    NO_CROP = "no_usable_crop"


Pixel = Annotated[int, Field(ge=0)]
Side = Annotated[int, Field(gt=0)]
Box = tuple[Pixel, Pixel, Side, Side]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class PersonScreeningResult(BaseModel):
    face_box: Box | None
    body_box: Box | None
    face_score: Score | None
    body_score: Score | None
    estimated_age: float | None = Field(
        ge=0,
        le=122,
        allow_inf_nan=False,
        description="Unrounded age regression; not verified actual age or minor probability.",
    )
    inference_mode: InferenceMode | None
    skip_reason: SkipReason | None


class MinorDetectionResponse(BaseModel):
    has_suspected_minor: bool = Field(
        description=(
            "Any evaluated person has an unrounded estimate below age_threshold. "
            "False also covers zero evaluated people."
        )
    )
    age_threshold: int = Field(ge=1, le=122)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    evaluated_person_count: int = Field(ge=0)
    skipped_person_count: int = Field(ge=0)
    persons: list[PersonScreeningResult]
    model_version: str
    policy_version: str
