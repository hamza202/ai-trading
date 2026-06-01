"""Runtime/deployment settings from environment (.env). Distinct from config.yaml,
which holds DOMAIN config (symbol, costs, barriers). Secrets/host/ports live here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv optional
    pass


@dataclass
class Settings:
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()
    )
    bridge_auth_token: str = os.getenv("BRIDGE_AUTH_TOKEN", "")
    storage_root: str = os.getenv("STORAGE_ROOT", "storage")
    model_dir: str = os.getenv("MODEL_DIR", "artifacts/models")
    news_api_key: str = os.getenv("NEWS_API_KEY", "")

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir)


def get_settings() -> Settings:
    return Settings()
