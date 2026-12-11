from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    app_env: str = "development"
    # No default: the app refuses to start without a real secret (scripts/setup.ps1 generates one).
    secret_key: str = Field(min_length=32)
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'dermai.db').as_posix()}"
    data_dir: Path = ROOT / "data"
    model_dir: Path = ROOT / "ml" / "artifacts"
    risk_protocol_path: Path = ROOT / "ml" / "config" / "risk_protocol.json"
    seg_model_path: Optional[Path] = None

    access_token_minutes: int = 30
    refresh_token_days: int = 7
    max_failed_logins: int = 5
    lockout_minutes: int = 15
    cors_origins: str = "http://localhost:5173,http://localhost:8081"

    max_upload_mb: int = 15
    allowed_extensions: str = "jpg,jpeg,png,webp"
    min_image_side: int = 128
    quality_check_background: bool = False   # enable for ordinary (non-dermoscopic) phone photos
    device: str = "cpu"
    top_n: int = 3

    storage_backend: str = "local"           # local | s3
    s3_bucket: Optional[str] = None
    s3_endpoint_url: Optional[str] = None    # e.g. MinIO http://localhost:9000
    s3_region: Optional[str] = None
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None

    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_from: str = "dermai@localhost"

    google_client_id: Optional[str] = None
    google_client_secret: Optional[str] = None
    oauth_redirect_base: str = "http://localhost:8000"
    frontend_url: str = "http://localhost:5173"

    @property
    def cors_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def ext_list(self) -> List[str]:
        return [e.strip().lower() for e in self.allowed_extensions.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
