"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Talent Market Scout."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = ""
    primary_model: str = "gemini-3.5-flash-lite"
    narrative_model: str = "gemini-2.5-flash"
    fallback_model: str = "gemini-2.5-flash"

    # Per-node temperature tuning (applied only to models that allow custom sampling)
    analytical_temperature: float = 0.0
    fallback_temperature: float = 0.1
    narrative_temperature: float = 0.2

    serpapi_api_key: str = ""
    serpapi_max_pages: int = 5
    serpapi_timeout_seconds: float = 15.0

    sqlite_path: str = "checkpoints.sqlite"
    database_url: str = ""
    local_store_path: str = "user_prefs.json"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "talent-market-scout"

    # Pipeline tuning defaults
    min_relevant_postings: int = 15
    batch_size: int = 30
    max_retries: int = 2
    max_concurrency: int = 4


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
