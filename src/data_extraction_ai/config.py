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

    # Models: local directories holding fine-tuned HF checkpoints. The loader never downloads; see model_url.
    classifier_path: Path | None = None
    ner_path: Path | None = None
    # Optional: a release ZIP with the model files, fetched at startup if the NER directory is incomplete.
    model_url: str | None = None  # https:// URL of the ZIP
    model_sha256: str | None = None  # required with model_url; the ZIP is verified before extraction
    device: str = "auto"  # auto | cpu | cuda
    max_length: int = 512

    # API
    max_upload_mb: int = 10

    @field_validator("classifier_path", "ner_path", "model_url", "model_sha256", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        return None if v in ("", None) else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
