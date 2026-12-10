from functools import lru_cache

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
    nudity_model_path: str | None = Field(default=None, min_length=1)
    image_request_timeout_seconds: float = Field(default=45.0, ge=0.1, le=240)
    age_model_dir: str | None = Field(default=None, min_length=1)
    age_estimation_config_path: str | None = Field(default=None, min_length=1)
    video_thumbnail_max_source_bytes: int = Field(default=256 * 1024 * 1024, ge=1)
    video_thumbnail_max_duration_seconds: int = Field(default=1_800, ge=1, le=86_400)
    video_thumbnail_max_random_window_seconds: float = Field(default=3.0, ge=0.1, le=60.0)
    video_thumbnail_max_output_width: int = Field(default=1_080, ge=320, le=4_096)
    video_thumbnail_max_output_height: int = Field(default=1_920, ge=320, le=4_096)
    video_thumbnail_total_timeout_seconds: int = Field(default=60, ge=1, le=600)


@lru_cache
def get_settings() -> Settings:
    return Settings()
