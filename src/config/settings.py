from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = None
    gemini_api_key2: str | None = None
    gemini_api_key3: str | None = None
    gemini_base_url: str | None = None
    gemini_model_name: str = "gemini-3-flash-preview"

    mongo_host: str = "localhost"
    mongo_port: int = 27017
    mongo_db_name: str = "mydatabase"
    mongo_username: str | None = None
    mongo_password: str | None = None
    mongo_auth_source: str = "admin"
    mongo_collection_name: str = "manual_text"
    mongo_max_pool_size: int = 100
    mongo_connect_timeout_ms: int = 5000
    mongo_socket_timeout_ms: int = 3000
    mongo_server_selection_timeout_ms: int = 5000

    semantic_chunk_url: str = "http://127.0.0.1:6000/v1/semantic_chunks"
    local_qwen_base_url: str = "http://localhost:8000/v1"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
