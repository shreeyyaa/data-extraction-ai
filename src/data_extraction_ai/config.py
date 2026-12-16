"""Central configuration, loaded from environment variables / .env (prefix DEAI_)."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEAI_", env_file=".env", extra="ignore")

    app_name: str = "Data Extraction AI"
    log_level: str = "INFO"

    # OCR
    ocr_lang: str = "en"
    ocr_use_gpu: bool = False
    ocr_version: str = "PP-OCRv5"  # PaddleOCR 3.x model family

    # Models: local directories holding fine-tuned HF checkpoints. Never auto-downloaded.
    classifier_path: Path | None = None
    ner_path: Path | None = None
    device: str = "auto"  # auto | cpu | cuda
    max_length: int = 512

    # API
    max_upload_mb: int = 10

    @field_validator("classifier_path", "ner_path", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        return None if v in ("", None) else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
