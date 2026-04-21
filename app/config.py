import os
from functools import lru_cache
from typing import List, Optional
from pydantic import BaseSettings, Field, validator


class Settings(BaseSettings):
    # app
    APP_NAME: str = "DocuVision"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # server
    HOST: str = "0.0.0.0"
    PORT: int = Field(8000, ge=1024, le=65535)
    WORKERS: int = Field(2, ge=1, le=16)
    RELOAD: bool = False

    # uploads
    MAX_FILE_SIZE_MB: int = 50
    MAX_BATCH_FILES: int = 10
    UPLOAD_DIR: str = Field("/tmp/docuvision_uploads")
    ALLOWED_EXTENSIONS: List[str] = [".pdf"]

    # paddleocr
    OCR_LANG: str = "en"
    OCR_USE_GPU: bool = False
    OCR_USE_ANGLE_CLS: bool = True
    OCR_DET_DB_THRESH: float = 0.3
    OCR_REC_THRESH: float = 0.5
    OCR_MIN_CONFIDENCE: float = 0.4

    # layoutlmv3
    LAYOUT_MODEL_NAME: str = "microsoft/layoutlmv3-base"
    LAYOUT_MODEL_VERSION: str = "1.0"
    LAYOUT_USE_GPU: bool = False
    LAYOUT_MAX_LENGTH: int = 512
    LAYOUT_CONFIDENCE_THRESHOLD: float = 0.70
    LAYOUT_BATCH_SIZE: int = 4

    # heuristic fallback
    FALLBACK_ENABLED: bool = True
    FALLBACK_MIN_CONFIDENCE: float = 0.50

    # retry
    MAX_RETRIES: int = 3
    RETRY_DELAY_SEC: float = 1.0

    # mlflow
    MLFLOW_TRACKING_URI: str = "http://mlflow:5000"
    MLFLOW_EXPERIMENT_NAME: str = "docuvision_extractions"
    MLFLOW_ARTIFACT_LOCATION: str = "/mlflow_artifacts"
    MLFLOW_ENABLED: bool = True
    MLFLOW_LOG_RAW_TEXT: bool = False

    # pdf processing
    PDF_DPI: int = 200
    PDF_MAX_PAGES: int = 20
    PDF_COLORSPACE: str = "RGB"
    PDF_ENHANCE_CONTRAST: bool = True

    # logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    LOG_FILE: Optional[str] = None

    # security
    API_KEY_ENABLED: bool = False
    API_KEY: Optional[str] = None

    # llm fallback (optional)
    llm_fallback_enabled: bool = False
    low_confidence_threshold: float = 0.5
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None

    # async job processing
    max_concurrent_jobs: int = 3
    max_batch_size: int = 10
    max_upload_mb: int = 50

    @validator("LOG_LEVEL")
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v = v.upper()
        if v not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}")
        return v

    @validator("UPLOAD_DIR", pre=True, always=True)
    def create_upload_dir(cls, v: str) -> str:
        os.makedirs(v, exist_ok=True)
        return v

    @validator("PDF_DPI")
    def validate_dpi(cls, v: int) -> int:
        if v < 72 or v > 600:
            raise ValueError("PDF_DPI must be between 72 and 600")
        return v

    @property
    def max_file_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @property
    def layout_device(self) -> str:
        return "cuda" if self.LAYOUT_USE_GPU else "cpu"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings: Settings = get_settings()
