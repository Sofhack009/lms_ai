"""
Configuration management for the LMS AI Core system.
"""
from typing import List, Optional, Union, Any
from pydantic_settings import BaseSettings
from pydantic import PostgresDsn, field_validator  # v2-compatible validator

import secrets
from pathlib import Path
import json


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    """
    # Application
    APP_NAME: str = "ShikshaSutram"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = secrets.token_urlsafe(32)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Database
    DATABASE_URL: Optional[PostgresDsn] = None

    # ML Model Settings
    MODEL_SAVE_PATH: Path = Path("dataset/models")
    TENSORBOARD_LOG_DIR: Path = Path("logs/tensorboard")
    CHECKPOINT_DIR: Path = Path("dataset/models/checkpoints")

    # OpenAI Settings
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL_NAME: str = "gpt-3.5-turbo"

    # HuggingFace Settings
    HUGGINGFACE_API_KEY: Optional[str] = None
    HUGGINGFACE_MODEL_NAME: str = "bert-base-uncased"

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Path = Path("logs/lms.log")

    # CORS
    BACKEND_CORS_ORIGINS: List[str] = ["*"]

    # Cache
    REDIS_URL: Optional[str] = None
    CACHE_TTL: int = 3600

    # Feature Flags
    ENABLE_LLM_FEATURES: bool = True
    ENABLE_NEURAL_NETWORK: bool = True
    ENABLE_CONTENT_RECOMMENDATION: bool = True

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        """
        Validate and process CORS origins.
        """
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, list):
            return v
        raise ValueError(f"Invalid CORS origins: {v}")

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def validate_database_url(cls, v: Optional[str]) -> Optional[str]:
        """
        Validate database URL.
        """
        if v is None:
            return None
        if not v.startswith(("postgresql://", "postgres://")):
            raise ValueError("Database URL must start with postgresql:// or postgres://")
        return v

    @field_validator("MODEL_SAVE_PATH", "TENSORBOARD_LOG_DIR", "CHECKPOINT_DIR", "LOG_FILE", mode="after")
    @classmethod
    def create_directories(cls, v: Path) -> Path:
        """
        Create necessary directories if they don't exist.
        """
        v.parent.mkdir(parents=True, exist_ok=True)
        return v

    class Config:
        """
        Pydantic configuration.
        """
        env_file = ".env"
        case_sensitive = True

        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: str) -> Any:
            if field_name == "BACKEND_CORS_ORIGINS":
                try:
                    return json.loads(raw_val)
                except json.JSONDecodeError:
                    return raw_val
            return raw_val


# Global settings instance
settings = Settings()

# Ensure required directories exist
for path in [
    settings.MODEL_SAVE_PATH,
    settings.TENSORBOARD_LOG_DIR,
    settings.CHECKPOINT_DIR,
    settings.LOG_FILE.parent,
]:
    path.mkdir(parents=True, exist_ok=True)
