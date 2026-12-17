"""Configuration and path resolution for the Retail Intelligence Platform."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SUPPLIED_CSV_PATH = Path(r"C:\Users\gaura\Downloads\retail_store_inventory.csv")
LOCAL_CSV_PATH = BASE_DIR / "data" / "retail_store_inventory.csv"


def _default_artifacts_dir() -> Path:
    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
        return Path("/tmp/retail_platform_artifacts")
    return BASE_DIR / "artifacts"


DEFAULT_ARTIFACTS_DIR = _default_artifacts_dir()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    base_dir: Path = BASE_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    sqlite_db_path: Path = (
        BASE_DIR / os.getenv("SQLITE_DB_PATH")
        if os.getenv("SQLITE_DB_PATH")
        else DEFAULT_ARTIFACTS_DIR / "retail_platform.db"
    )
    model_cache_path: Path = (
        BASE_DIR / os.getenv("MODEL_CACHE_PATH")
        if os.getenv("MODEL_CACHE_PATH")
        else DEFAULT_ARTIFACTS_DIR / "model_cache.joblib"
    )
    app_host: str = os.getenv("APP_HOST", "127.0.0.1")
    app_port: int = int(os.getenv("APP_PORT", "8000"))

    # Optional external LLM (disabled unless OPENAI_API_KEY is supplied)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    # Optional LSTM toggle (only runs if tensorflow is also installed)
    enable_lstm: bool = os.getenv("ENABLE_LSTM", "false").strip().lower() in {"1", "true", "yes"}

    # Upload guardrails
    max_upload_bytes: int = 25 * 1024 * 1024

    # Documented operational assumption defaults (missing from supplied CSV)
    default_lead_time_days: float = 3.0
    default_safety_days: float = 1.5
    default_target_cover_days: float = 7.0
    default_low_cover_days: float = 2.0
    default_excess_cover_days: float = 10.0
    default_demand_change_pct: float = 35.0


def resolve_csv_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the active retail inventory CSV path.

    Priority:
    1. Explicit path argument or DATA_CSV_PATH environment variable (must exist; no silent fallback).
    2. Supplied desktop/downloads CSV path if available.
    3. Portable project-local CSV path (data/retail_store_inventory.csv).
    """
    env_path = os.getenv("DATA_CSV_PATH", "").strip()
    chosen = explicit_path or (env_path if env_path else None)
    if chosen is not None:
        candidate = Path(chosen)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if not candidate.exists():
            raise FileNotFoundError(
                f"Configured CSV file not found at '{candidate}'. "
                "Update DATA_CSV_PATH / --data-path or place retail_store_inventory.csv in data/."
            )
        return candidate

    if SUPPLIED_CSV_PATH.exists():
        return SUPPLIED_CSV_PATH
    if LOCAL_CSV_PATH.exists():
        return LOCAL_CSV_PATH

    raise FileNotFoundError(
        "Primary dataset not found. Expected either "
        f"'{SUPPLIED_CSV_PATH}' or '{LOCAL_CSV_PATH}'. "
        "Please supply the CSV path via DATA_CSV_PATH or --data-path."
    )
