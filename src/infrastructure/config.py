from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: str = Field(..., min_length=1)
    openai_standardization_model: str = "gpt-4o-mini"
    openai_conversation_model: str = "gpt-4o"
    openai_max_retries: int = Field(default=3, ge=1, le=10)
    openai_timeout_seconds: int = Field(default=30, ge=5, le=120)

    redis_url: str = "redis://localhost:6379/0"
    redis_cache_ttl_seconds: int = Field(default=86400, ge=60)
    redis_session_ttl_seconds: int = Field(default=3600, ge=60)

    dataset_input_path: str = "Dataset_GenAI_reto1.csv"
    dataset_output_path: str = "standardized_output.csv"

    batch_size: int = Field(default=10, ge=1, le=50)
    batch_concurrency: int = Field(default=5, ge=1, le=20)

    log_level: str = "INFO"
    app_env: str = "development"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
