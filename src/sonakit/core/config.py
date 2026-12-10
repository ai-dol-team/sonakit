from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SONAKIT_", case_sensitive=False)

    app_name: str = "SonaKit"
    app_version: str = "0.1.0"
    service_name: str = Field(
        default="sonakit",
        pattern=r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$",
        validation_alias="SERVICE_NAME",
    )
    host: str = "0.0.0.0"
    port: int = 62793
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default_factory=list)
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    max_image_dimension: int = 16_384
    image_concurrency: int = 2
    nudity_concurrency: int = Field(default=1, ge=1, le=8)
    nudity_queue_timeout_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    nudity_model_path: str | None = Field(default=None, min_length=1)
    nudity_inference_resolution: Literal[320, 640] = 640
    age_model_dir: str | None = Field(default=None, min_length=1)
    age_concurrency: int | None = Field(default=None, ge=1, le=8)
    age_upload_concurrency: int = Field(default=4, ge=1, le=32)
    age_queue_max_requests: int = Field(default=8, ge=1, le=128)
    age_queue_max_bytes: int = Field(default=40 * 1024 * 1024, gt=0)
    age_queue_timeout_seconds: float = Field(default=5.0, ge=0.1, le=60)
    age_upload_timeout_seconds: float = Field(default=30.0, ge=0.1, le=120)
    age_processing_timeout_seconds: float = Field(default=15.0, ge=0.1, le=120)
    age_max_faces: int = Field(default=32, ge=1, le=128)
    age_max_tiles: int = Field(default=20, ge=1, le=64)
    video_thumbnail_concurrency: int = Field(default=2, ge=1, le=32)
    video_thumbnail_max_duration_seconds: int = Field(default=1_800, ge=1, le=86_400)
    video_thumbnail_max_random_window_seconds: float = Field(default=3.0, ge=0.1, le=60.0)
    video_thumbnail_max_output_width: int = Field(default=1_080, ge=320, le=4_096)
    video_thumbnail_ffprobe_timeout_seconds: int = Field(default=15, ge=1, le=180)
    video_thumbnail_ffmpeg_timeout_seconds: int = Field(default=30, ge=1, le=180)
    video_thumbnail_total_timeout_seconds: int = Field(default=60, ge=1, le=600)
    video_thumbnail_jpeg_quality: int = Field(default=2, ge=2, le=31)


@lru_cache
def get_settings() -> Settings:
    return Settings()
