"""Typed application configuration for the 100% Python + SQLite free stack."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_name: str = "parkinsons-care-monitor"
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    # Dual-SQLite Privacy-by-Design paths anchored to project root (zero external DB server)
    pii_database_url: str = f"sqlite:///{DEFAULT_DATA_DIR / 'patient_pii.db'}"
    clinical_database_url: str = f"sqlite:///{DEFAULT_DATA_DIR / 'clinical.db'}"
    ephemeral_media_dir: Path = DEFAULT_DATA_DIR / "ephemeral_media"
    raw_media_default_ttl_hours: int = 24

    # Session cookie settings (server-side session tokens stored hashed in clinical.db)
    session_cookie_name: str = "pcm_session"
    session_ttl_hours: int = 12
    seed_demo_data: bool = True

    # Free LLM adapter configuration
    llm_provider: str = "mock"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"


@lru_cache
def get_settings() -> Settings:
    return Settings()
