"""Configuration for the Phase 9 FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BUNDLE_PATH = (
    PROJECT_ROOT
    / "models"
    / "anomaly_detection"
    / "experiment_05"
    / "outputs"
    / "phase7_evaluation"
    / "phase7_selected_model_bundle.joblib"
)

DEFAULT_TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "data_engineering"
    / "04_final_dataset"
    / "FAIR_chrono_train.csv"
)

DEFAULT_FORECAST_BUNDLE_PATH = (
    PROJECT_ROOT
    / "forecasting"
    / "artifacts"
    / "forecast_bundle.joblib"
)


def _default_cors_origins() -> list[str]:
    raw = os.getenv("MOTOR_TWIN_CORS_ORIGINS", "")
    if raw.strip():
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


@dataclass(frozen=True)
class BackendSettings:
    """Runtime configuration for the single-worker prototype FastAPI service."""

    app_title: str = "F.A.I.R. Brushed DC Motor Digital Twin API"
    app_version: str = "0.9.0"
    cors_origins: list[str] = field(default_factory=_default_cors_origins)
    history_limit: int = 250
    max_active_sessions: int = 32
    max_total_sessions: int = 128
    closed_session_ttl_seconds: float = 3600.0
    abandoned_session_ttl_seconds: float = 7200.0
    bundle_path: Path = DEFAULT_BUNDLE_PATH
    train_data_path: Path = DEFAULT_TRAIN_DATA_PATH
    forecast_bundle_path: Path = DEFAULT_FORECAST_BUNDLE_PATH
    max_active_producers: int = 4
    max_total_producers: int = 32
    orchestration_loopback_url: str = field(
        default_factory=lambda: os.getenv("MOTOR_TWIN_LOOPBACK_URL", "http://127.0.0.1:8000")
    )
    orchestration_request_deadline_seconds: float = 6.0
    log_level: str = os.getenv("MOTOR_TWIN_LOG_LEVEL", "INFO")
