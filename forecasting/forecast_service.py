"""
Read-only inference service for Phase 12 short-horizon vibration forecasts.

Implements conservative threshold-crossing semantics:
  - Median forecast crossing (predicted[h] > threshold)
  - Conservative lower-bound crossing (lower_band[h] > threshold)
  - Uncertainty-only overlap (upper_band[h] > threshold while predicted[h] <= threshold)
Never reports forecasts as confirmed faults, failures, or Remaining Useful Life (RUL).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from forecasting.dataset_builder import TARGET_FEATURES


DEFAULT_FORECAST_BUNDLE = (
    Path(__file__).resolve().parent / "artifacts" / "forecast_bundle.joblib"
)


def _predict_array(model_name: str, model_obj: Any, x_row: np.ndarray, horizon: int) -> np.ndarray:
    if model_name == "persistence":
        return np.repeat(x_row[:, -1:], horizon, axis=1)
    if model_name == "moving_average_3":
        mean_val = np.mean(x_row[:, -3:], axis=1, keepdims=True)
        return np.repeat(mean_val, horizon, axis=1)
    if model_name == "moving_average_5":
        mean_val = np.mean(x_row[:, -5:], axis=1, keepdims=True)
        return np.repeat(mean_val, horizon, axis=1)
    return np.asarray(model_obj.predict(x_row), dtype=np.float64)


def evaluate_threshold_crossing(
    predicted: Sequence[float],
    lower_band: Sequence[float],
    upper_band: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Classify projected crossings relative to the 3V reference investigation threshold."""
    median_step: int | None = None
    lower_step: int | None = None
    upper_overlap = False

    for idx, (pred, low, high) in enumerate(zip(predicted, lower_band, upper_band), start=1):
        if lower_step is None and low > threshold:
            lower_step = idx
        if median_step is None and pred > threshold:
            median_step = idx
        if high > threshold and pred <= threshold:
            upper_overlap = True

    if lower_step is not None:
        warning_level = "lower_bound_crossing"
        message = (
            f"Conservative lower uncertainty bound exceeds the 3V investigation threshold "
            f"starting at step +{lower_step} (higher-confidence projected trend shift; "
            "still a statistical projection, not a confirmed fault or failure)."
        )
    elif median_step is not None:
        warning_level = "median_crossing"
        message = (
            f"Median forecast exceeds the 3V investigation threshold starting at step "
            f"+{median_step} (moderate confidence — review uncertainty band before acting; "
            "not a confirmed fault or failure)."
        )
    elif upper_overlap:
        warning_level = "uncertainty_overlap"
        message = (
            "Projected trend remains within the 3V investigation threshold, "
            "but the upper uncertainty band overlaps the threshold. No crossing alert raised."
        )
    else:
        warning_level = "none"
        message = (
            "Projected short-horizon trend and uncertainty band remain within "
            "the 3V reference investigation threshold."
        )

    return {
        "threshold_value": float(threshold),
        "threshold_type": "3V_reference_investigation_threshold",
        "is_failure_prediction": False,
        "median_crossing_step": median_step,
        "lower_bound_crossing_step": lower_step,
        "uncertainty_only_overlap": upper_overlap,
        "warning_level": warning_level,
        "warning_message": message,
    }


class ForecastService:
    """Thread-safe, read-only loader and predictor for the Phase 12 forecast bundle."""

    def __init__(self, bundle_path: Path | str = DEFAULT_FORECAST_BUNDLE) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Forecast bundle not found: {self.bundle_path}")
        bundle = joblib.load(self.bundle_path)
        self.lookback: int = int(bundle["lookback_windows"])
        self.horizon: int = int(bundle["horizon_windows"])
        self.target_features: tuple[str, ...] = tuple(bundle.get("target_features", TARGET_FEATURES))
        self._features: dict[str, Any] = bundle["features"]
        self._report: dict[str, Any] = bundle["report"]

    def get_info(self) -> dict[str, Any]:
        """Return full methodology, split counts, metrics, baseline comparisons, and limitations."""
        return self._report

    def predict(self, feature: str, observations: Sequence[float]) -> dict[str, Any]:
        if feature not in self._features:
            raise ValueError(
                f"Unsupported forecast feature '{feature}'. Supported: {list(self.target_features)}"
            )
        if len(observations) < self.lookback:
            raise ValueError(
                f"At least {self.lookback} observations are required for '{feature}' "
                f"(received {len(observations)})."
            )

        tail = observations[-self.lookback :]
        cleaned: list[float] = []
        for val in tail:
            if isinstance(val, bool):
                raise ValueError("Observations cannot contain boolean values.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Observations must be finite floats (got {val!r}).")
            cleaned.append(fval)

        x_row = np.asarray([cleaned], dtype=np.float64)
        feat_cfg = self._features[feature]
        model_name = str(feat_cfg["selected_model_name"])
        model_obj = feat_cfg["model"]

        pred = _predict_array(model_name, model_obj, x_row, self.horizon)[0]
        low_offsets = np.asarray(feat_cfg["residual_lower_offsets"], dtype=np.float64)
        high_offsets = np.asarray(feat_cfg["residual_upper_offsets"], dtype=np.float64)

        lower_band = pred + low_offsets
        upper_band = pred + high_offsets
        threshold_p95 = float(feat_cfg["investigation_threshold_p95"])

        warning = evaluate_threshold_crossing(
            predicted=pred.tolist(),
            lower_band=lower_band.tolist(),
            upper_band=upper_band.tolist(),
            threshold=threshold_p95,
        )

        return {
            "feature": feature,
            "model_name": model_name,
            "beats_persistence_on_validation": bool(feat_cfg["beats_persistence_on_validation"]),
            "lookback_windows": self.lookback,
            "horizon_steps": list(range(1, self.horizon + 1)),
            "last_observed_value": float(cleaned[-1]),
            "predicted": [float(v) for v in pred],
            "lower_band": [float(v) for v in lower_band],
            "upper_band": [float(v) for v in upper_band],
            "unit_note": "raw (uncalibrated dataset units)",
            "is_rul_prediction": False,
            "early_warning": warning,
        }
