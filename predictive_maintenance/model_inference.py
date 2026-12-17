"""
Phase 8 Model Inference Service.

Loads the frozen Phase 7 selected Isolation Forest bundle (G3_VIB_ONLY_8_LOG)
read-only, enforces exact feature order and input validation (rejecting missing,
non-finite, or negative band-power values without silent clamping), applies
log1p + StandardScaler preprocessing, and outputs normality scores and flags.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np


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

BAND_POWER_FEATURES = (
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
)

REQUIRED_BUNDLE_KEYS = (
    "selected_model",
    "feature_group",
    "model",
    "scaler",
    "threshold",
    "features",
    "log_band_power",
    "reference_phase",
    "fit_recordings",
)


def load_phase7_bundle(bundle_path: Path | str = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load and validate the frozen Phase 7 selected model bundle."""
    path = Path(bundle_path)
    if not path.is_file():
        raise FileNotFoundError(f"Phase 7 model bundle not found: {path}")

    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError("Phase 7 bundle must be a dictionary.")

    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Phase 7 bundle missing required keys: {missing}")

    if not bundle.get("log_band_power", False):
        raise ValueError("Expected G3_VIB_ONLY_8_LOG bundle with log_band_power=True.")

    return bundle


def validate_and_transform_window(
    record: Mapping[str, Any],
    features: list[str] | tuple[str, ...],
    log_band_power: bool,
    scaler: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate a single window dict, apply log1p to band powers in exact feature order,
    and return (model_space_vector_1d, scaled_matrix_2d).
    Raises ValueError on missing keys, non-numeric values, non-finite values, or
    negative band-power values (no silent clamping).
    """
    missing = [feat for feat in features if feat not in record]
    if missing:
        raise ValueError(f"Input window missing required vibration features: {missing}")

    ordered_values: list[float] = []
    for feat in features:
        raw_val = record[feat]
        if isinstance(raw_val, bool):
            raise ValueError(f"Feature '{feat}' cannot be boolean: {raw_val!r}")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{feat}' must be numeric, got {raw_val!r}") from exc

        if not math.isfinite(val):
            raise ValueError(f"Feature '{feat}' must be finite, got {val!r}")

        if feat in BAND_POWER_FEATURES:
            if val < 0.0:
                raise ValueError(
                    f"Band-power feature '{feat}' cannot be negative (got {val!r})."
                )
            if log_band_power:
                val = math.log1p(val)

        ordered_values.append(val)

    model_space = np.asarray(ordered_values, dtype=np.float64)
    scaled = scaler.transform(model_space.reshape(1, -1))
    return model_space, scaled


class AnomalyInferenceService:
    """Stateless inference wrapper around the frozen Phase 7 Isolation Forest bundle."""

    def __init__(self, bundle_path: Path | str = DEFAULT_BUNDLE_PATH) -> None:
        self.bundle_path = Path(bundle_path)
        self.bundle = load_phase7_bundle(self.bundle_path)
        self.model = self.bundle["model"]
        self.scaler = self.bundle["scaler"]
        self.threshold = float(self.bundle["threshold"])
        self.features = list(self.bundle["features"])
        self.log_band_power = bool(self.bundle["log_band_power"])
        self.model_name = str(self.bundle["selected_model"])
        self.feature_group = str(self.bundle["feature_group"])
        self.reference_phase = str(self.bundle["reference_phase"])
        self.environment = dict(self.bundle.get("environment", {}))

    def score_window(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Score a single 100 ms feature window using exact Phase 7 convention."""
        model_space, scaled = validate_and_transform_window(
            record,
            self.features,
            self.log_band_power,
            self.scaler,
        )
        score = float(self.model.decision_function(scaled)[0])
        is_anomalous = bool(score < self.threshold)
        prediction = -1 if is_anomalous else 1
        return {
            "model_name": self.model_name,
            "feature_group": self.feature_group,
            "reference_phase": self.reference_phase,
            "normality_score": score,
            "threshold": self.threshold,
            "score_margin": score - self.threshold,
            "is_anomalous": is_anomalous,
            "prediction": prediction,
            "transformed_features": dict(zip(self.features, model_space.tolist())),
        }
