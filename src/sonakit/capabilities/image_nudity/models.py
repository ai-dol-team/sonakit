from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class NudityClass(StrEnum):
    FEMALE_GENITALIA_COVERED = "FEMALE_GENITALIA_COVERED"
    FACE_FEMALE = "FACE_FEMALE"
    BUTTOCKS_EXPOSED = "BUTTOCKS_EXPOSED"
    FEMALE_BREAST_EXPOSED = "FEMALE_BREAST_EXPOSED"
    FEMALE_GENITALIA_EXPOSED = "FEMALE_GENITALIA_EXPOSED"
    MALE_BREAST_EXPOSED = "MALE_BREAST_EXPOSED"
    ANUS_EXPOSED = "ANUS_EXPOSED"
    FEET_EXPOSED = "FEET_EXPOSED"
    BELLY_COVERED = "BELLY_COVERED"
    FEET_COVERED = "FEET_COVERED"
    ARMPITS_COVERED = "ARMPITS_COVERED"
    ARMPITS_EXPOSED = "ARMPITS_EXPOSED"
    FACE_MALE = "FACE_MALE"
    BELLY_EXPOSED = "BELLY_EXPOSED"
    MALE_GENITALIA_EXPOSED = "MALE_GENITALIA_EXPOSED"
    ANUS_COVERED = "ANUS_COVERED"
    FEMALE_BREAST_COVERED = "FEMALE_BREAST_COVERED"
    BUTTOCKS_COVERED = "BUTTOCKS_COVERED"


DEFAULT_CENSOR_CLASSES = (
    NudityClass.FEMALE_GENITALIA_EXPOSED,
    NudityClass.MALE_GENITALIA_EXPOSED,
    NudityClass.FEMALE_BREAST_EXPOSED,
    NudityClass.BUTTOCKS_EXPOSED,
    NudityClass.ANUS_EXPOSED,
)

PixelCoordinate = Annotated[int, Field(ge=0)]


class Detection(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_name: NudityClass = Field(alias="class", description="Detected body-region category.")
    score: float = Field(
        ge=0,
        le=1,
        description="Model confidence for this region; not an image-level violation probability.",
    )
    box: tuple[PixelCoordinate, PixelCoordinate, PixelCoordinate, PixelCoordinate] = Field(
        description=(
            "[x, y, width, height] in pixels of the EXIF-oriented image. "
            "The top-left corner is the origin; boxes are clipped to image bounds."
        ),
    )


class DetectionResponse(BaseModel):
    width: int = Field(gt=0, description="EXIF-oriented image width in pixels.")
    height: int = Field(gt=0, description="EXIF-oriented image height in pixels.")
    count: int = Field(ge=0, description="Number of regions remaining after request filtering.")
    model: str = Field(description="Model identifier used for inference.")
    detections: list[Detection]
