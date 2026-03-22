import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "NM i AI 2026 - Tripletex Agent"
    version: str = "1.0.0"
    log_level: str = "INFO"
    environment: str = "development"
    
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"  # Flash is fast and cheap for this

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
