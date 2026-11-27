from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    database_url: SecretStr
    jwt_secret_key: SecretStr | None = None
    llm_provider: str = "groq"
    llm_api_key: SecretStr | None = None
    llm_model: str = "llama-3.3-70b-versatile"
    app_env: str = "production"
    log_level: str = "INFO"
    allow_sandbox_deposits: bool = False


settings = Settings()
