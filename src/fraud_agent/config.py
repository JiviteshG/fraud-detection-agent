from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="FRAUD_", extra="ignore")

    database_url: str = "postgresql://fraud:fraud@localhost:5433/fraud"
    model_path: str = "artifacts/model.joblib"
    # Any LangChain model string, for example "openai:gpt-4o-mini".
    # Empty means no LLM: explanations come from a plain template.
    llm_model: str = ""
    llm_timeout_s: float = 20.0
    # "name:key" pairs separated by commas. No default, so the API fails closed.
    analyst_keys: str = ""
    ingest_key: str = ""
    lease_seconds: int = 60
    max_attempts: int = 4
    # Test hook: kill the process at a named point. Never set this in a deployment.
    crash_at: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
