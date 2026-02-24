from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"
    data_dir: str = ".data"
    sqlite_path: str = ".data/processmap.db"

    llm_provider: str = "none"  # none|openai
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    telegram_bot_token: str | None = None
    telegram_allowed_chat_ids: str | None = None  # comma separated


settings = Settings()
