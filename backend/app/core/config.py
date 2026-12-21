from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "PulseChurn Survival & Churn Intelligence API"
    app_version: str = "2.1.0"
    environment: str = "development"
    database_url: str = "sqlite:///./pulsechurn.db"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Security & limits
    admin_api_key: str = ""
    max_batch_upload_bytes: int = 5 * 1024 * 1024  # 5 MB
    max_batch_rows: int = 10_000

    # Configurable KS drift thresholds
    drift_p_value_threshold: float = 0.05
    drift_ks_stat_threshold: float = 0.15

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_runtime_settings(self) -> None:
        if self.environment.lower() == "production" and len(self.admin_api_key.strip()) < 16:
            raise ValueError(
                "ADMIN_API_KEY (>= 16 chars) must be set when ENVIRONMENT=production."
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()
