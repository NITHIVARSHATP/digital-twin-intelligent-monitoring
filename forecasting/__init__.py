"""Phase 12 short-horizon vibration feature forecasting package (NOT RUL)."""

from forecasting.dataset_builder import (
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    TARGET_FEATURES,
    RecordingForecastSplit,
    build_chronological_forecast_splits,
    build_lag_sequences,
)
from forecasting.forecast_service import ForecastService

__all__ = [
    "DEFAULT_HORIZON",
    "DEFAULT_LOOKBACK",
    "TARGET_FEATURES",
    "RecordingForecastSplit",
    "build_chronological_forecast_splits",
    "build_lag_sequences",
    "ForecastService",
]
