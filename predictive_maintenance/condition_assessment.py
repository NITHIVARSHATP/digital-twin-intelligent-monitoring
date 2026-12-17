"""
Phase 8 Condition Assessment, Persistence Alerting & Separated Explainability.

Consumes normality scores from the frozen Phase 7 Isolation Forest bundle
without altering scores or thresholds. Provides:
  - Operating regime context (3V_REGIME, 5V_REGIME, LOW_OR_ZERO_POWER, UNKNOWN_OR_TRANSITION_REGIME)
  - Resettable sliding-window persistence + hysteresis alert tracker
  - Provisional operational deviation categories (reference/calibration-derived only)
  - Regime-aware alert interpretation & cautious maintenance recommendations
  - Separated explainability (log1p vibration space vs original-unit operating context)
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from predictive_maintenance.model_inference import (
    BAND_POWER_FEATURES,
    DEFAULT_BUNDLE_PATH,
    PROJECT_ROOT,
    AnomalyInferenceService,
)


DEFAULT_TRAIN_DATA = (
    PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_chrono_train.csv"
)

ALL_OPERATING_FEATURES = (
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
)

OPERATING_UNITS = {
    "speed_rpm": "RPM",
    "Current": "A",
    "Voltage": "V",
    "temp_mot": "degC",
    "temp_amb": "degC",
}

# Empirically observed F.A.I.R. voltage/current regime boundaries:
# - Shutdown/low-power records: Voltage 0.0022..0.7952 V, Current -0.1857..0.0084 A
# - Energized 3V recordings (01-Start 3V & 03-Re_start 3V): 2.3989..3.6696 V
# - Energized 5V recordings (02-Change 5V & 04-Change 5V): 4.2698..5.6164 V
LOW_POWER_VOLTAGE_MAX = 1.0
LOW_POWER_CURRENT_MIN = 0.1
REGIME_3V_MIN = 2.35
REGIME_3V_MAX = 3.70
REGIME_5V_MIN = 4.20
REGIME_5V_MAX = 5.75


def _require_finite_float(record: Mapping[str, Any], key: str) -> float:
    if key not in record:
        raise ValueError(f"Input window missing required field: '{key}'")
    raw = record[key]
    if isinstance(raw, bool):
        raise ValueError(f"Field '{key}' cannot be boolean: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{key}' must be numeric, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Field '{key}' must be finite, got {val!r}")
    return val


def detect_operating_regime(record: Mapping[str, Any]) -> dict[str, Any]:
    """
    Classify operating context from Voltage and Current without altering
    Isolation Forest scores or thresholds.
    """
    voltage = _require_finite_float(record, "Voltage")
    current = _require_finite_float(record, "Current")
    speed_rpm = _require_finite_float(record, "speed_rpm") if "speed_rpm" in record else None

    if voltage < LOW_POWER_VOLTAGE_MAX or current < LOW_POWER_CURRENT_MIN:
        regime = "LOW_OR_ZERO_POWER"
        note = "Near-zero electrical input detected (shutdown, coast-down, or acquisition anomaly)."
        matches_3v_ref = False
    elif REGIME_3V_MIN <= voltage <= REGIME_3V_MAX:
        regime = "3V_REGIME"
        note = "Operating within the observed 3V reference voltage range (2.35-3.70 V)."
        matches_3v_ref = True
    elif REGIME_5V_MIN <= voltage <= REGIME_5V_MAX:
        regime = "5V_REGIME"
        note = "Operating in 5V higher-speed regime (4.20-5.75 V); shifts vs 3V baseline are expected."
        matches_3v_ref = False
    else:
        regime = "UNKNOWN_OR_TRANSITION_REGIME"
        note = (
            f"Voltage ({voltage:.3f} V) falls outside observed 3V (2.35-3.70 V) "
            "and 5V (4.20-5.75 V) steady operating bands."
        )
        matches_3v_ref = False

    return {
        "regime": regime,
        "voltage_v": voltage,
        "current_a": current,
        "speed_rpm": speed_rpm,
        "matches_3v_reference_regime": matches_3v_ref,
        "context_note": note,
    }


class PersistenceAlertTracker:
    """
    Resettable sliding-window persistence & hysteresis state tracker.

    Trigger: activates persistent alert when consecutive_anomalous >= 3 OR
             anomalous windows in the last 5 >= 4.
    Clearance: clears active alert only after consecutive_normal >= 3.
    """

    def __init__(
        self,
        window_size: int = 5,
        consecutive_trigger: int = 3,
        sliding_trigger: int = 4,
        clear_consecutive: int = 3,
    ) -> None:
        self.window_size = int(window_size)
        self.consecutive_trigger = int(consecutive_trigger)
        self.sliding_trigger = int(sliding_trigger)
        self.clear_consecutive = int(clear_consecutive)
        self._recent: deque[bool] = deque(maxlen=self.window_size)
        self._consecutive_anomalous = 0
        self._consecutive_normal = 0
        self._alert_active = False
        self._total_windows = 0

    def reset(self) -> None:
        """Reset all tracking state cleanly."""
        self._recent.clear()
        self._consecutive_anomalous = 0
        self._consecutive_normal = 0
        self._alert_active = False
        self._total_windows = 0

    def update(self, is_anomalous: bool) -> dict[str, Any]:
        """Update tracker with one window's anomaly flag and return persistence state."""
        flag = bool(is_anomalous)
        self._total_windows += 1
        self._recent.append(flag)

        if flag:
            self._consecutive_anomalous += 1
            self._consecutive_normal = 0
        else:
            self._consecutive_normal += 1
            self._consecutive_anomalous = 0

        recent_anom_count = sum(1 for x in self._recent if x)
        just_cleared = False

        if not self._alert_active:
            if (
                self._consecutive_anomalous >= self.consecutive_trigger
                or recent_anom_count >= self.sliding_trigger
            ):
                self._alert_active = True
        else:
            if self._consecutive_normal >= self.clear_consecutive:
                self._alert_active = False
                just_cleared = True

        if self._alert_active:
            state = "PERSISTENT_ALERT_ACTIVE"
        elif just_cleared:
            state = "PERSISTENT_ALERT_CLEARED"
        elif flag:
            state = "TRANSIENT_DEVIATION"
        else:
            state = "NORMAL"

        return {
            "persistence_state": state,
            "alert_active": self._alert_active,
            "consecutive_anomalous": self._consecutive_anomalous,
            "consecutive_normal": self._consecutive_normal,
            "recent_anomalous_count": recent_anom_count,
            "recent_window_count": len(self._recent),
            "total_windows_seen": self._total_windows,
        }


def classify_provisional_deviation_category(
    score: float,
    threshold: float,
    calib_min: float,
    persistence: Mapping[str, Any],
    regime_info: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Map score, persistence state, and operating regime into a provisional
    operational deviation category and regime-aware alert interpretation.
    Uses only reference/calibration anchors (never evaluation-set extremes).
    """
    regime = regime_info["regime"]
    alert_active = bool(persistence["alert_active"])
    is_anomalous = score < threshold

    if regime == "LOW_OR_ZERO_POWER":
        return {
            "provisional_category": "PROVISIONAL_LOW_POWER_OR_ACQ_CHECK",
            "alert_interpretation": "LOW_POWER_OR_ACQUISITION_CHECK",
            "actionable_escalation": False,
        }

    if not alert_active:
        if is_anomalous or persistence["persistence_state"] == "PERSISTENT_ALERT_CLEARED":
            return {
                "provisional_category": "PROVISIONAL_TRANSIENT_DEVIATION",
                "alert_interpretation": "TRANSIENT_NON_PERSISTENT_DEVIATION",
                "actionable_escalation": False,
            }
        return {
            "provisional_category": "PROVISIONAL_WITHIN_REF_BASELINE",
            "alert_interpretation": "WITHIN_3V_REFERENCE_BASELINE",
            "actionable_escalation": False,
        }

    # Persistent deviation active: severity band anchored strictly to calibration tail (calib_min)
    cat = (
        "PROVISIONAL_PERSISTENT_HIGH_DEVIATION"
        if score < calib_min
        else "PROVISIONAL_PERSISTENT_ELEVATED"
    )

    if regime == "3V_REGIME":
        return {
            "provisional_category": cat,
            "alert_interpretation": "PERSISTENT_3V_BASELINE_DEVIATION",
            "actionable_escalation": True,
        }
    if regime == "5V_REGIME":
        return {
            "provisional_category": cat,
            "alert_interpretation": "PERSISTENT_DEVIATION_UNDER_5V_REGIME",
            "actionable_escalation": False,
        }
    return {
        "provisional_category": cat,
        "alert_interpretation": "PERSISTENT_DEVIATION_UNKNOWN_REGIME",
        "actionable_escalation": False,
    }


def build_recommendations(
    category_info: Mapping[str, Any],
    regime_info: Mapping[str, Any],
    vibration_deviations: list[dict[str, Any]],
) -> list[str]:
    """Generate cautious, non-diagnostic operational recommendations."""
    interp = category_info["alert_interpretation"]
    regime = regime_info["regime"]
    top_vib = vibration_deviations[0]["feature"] if vibration_deviations else "vibration features"

    if interp == "WITHIN_3V_REFERENCE_BASELINE":
        return [
            "No persistent vibration deviation relative to the 01-Start 3V reference.",
            "Continue routine monitoring.",
        ]

    if interp == "TRANSIENT_NON_PERSISTENT_DEVIATION":
        return [
            f"Isolated/transient deviation observed (largest statistical shift in {top_vib}); persistence threshold not reached.",
            "Continue observing subsequent windows before escalating.",
        ]

    if interp == "LOW_POWER_OR_ACQUISITION_CHECK":
        return [
            "Near-zero electrical input detected (Voltage < 1.0 V or Current < 0.1 A).",
            "Verify motor power supply, coast-down state, and sensor/DAQ channel integrity before interpreting vibration scores.",
        ]

    if interp == "PERSISTENT_DEVIATION_UNDER_5V_REGIME":
        return [
            "Persistent statistical deviation from the 3V reference observed during 5V operation; this does NOT confirm motor damage.",
            "Higher vibration amplitude and spectral shifts are expected at elevated 5V speed/voltage relative to a 3V baseline.",
            "Compare current readings against an appropriate 5V reference baseline before initiating maintenance escalation.",
        ]

    if interp == "PERSISTENT_DEVIATION_UNKNOWN_REGIME":
        return [
            f"Persistent statistical deviation observed while Voltage ({regime_info['voltage_v']:.2f} V) is outside steady 3V/5V operating bands.",
            "Confirm whether the motor is undergoing an intentional setpoint transition before escalating maintenance.",
        ]

    # PERSISTENT_3V_BASELINE_DEVIATION (3V_REGIME)
    return [
        f"Persistent statistical vibration deviation detected under matched {regime} conditions (top shifted feature: {top_vib}).",
        "Schedule a cautious physical inspection (mounting, coupling, bearings, and brush/commutator condition) to investigate the deviation.",
        "Note: Anomaly detection indicates deviation from the 01-Start 3V reference, not a confirmed fault class.",
    ]


class SeparatedExplainer:
    """
    Computes statistical deviations relative to the 01-Start 3V fit reference:
      - vibration_mechanical: evaluated in the EXACT model feature order & log1p space
      - operating_context: evaluated separately in original physical units
    """

    def __init__(
        self,
        vib_features: list[str],
        log_band_power: bool,
        fit_recordings: list[str],
        train_csv_path: Path | str = DEFAULT_TRAIN_DATA,
    ) -> None:
        self.vib_features = list(vib_features)
        self.log_band_power = bool(log_band_power)
        self.operating_features = list(ALL_OPERATING_FEATURES)

        df = pd.read_csv(train_csv_path)
        ref_df = df[
            (df["phase"] == "01-Start 3V") & (df["recording"].isin(fit_recordings))
        ].copy()
        if ref_df.empty:
            raise ValueError("Reference fit recordings not found for explainability profile.")

        self.vib_profile = self._build_profile(ref_df, self.vib_features, apply_log=self.log_band_power)
        self.op_profile = self._build_profile(ref_df, self.operating_features, apply_log=False)

    @staticmethod
    def _build_profile(
        ref_df: pd.DataFrame,
        features: list[str],
        apply_log: bool,
    ) -> list[dict[str, Any]]:
        rows = []
        for feat in features:
            vals = ref_df[feat].to_numpy(dtype=np.float64)
            if apply_log and feat in BAND_POWER_FEATURES:
                vals = np.log1p(vals)
            med = float(np.median(vals))
            q1 = float(np.percentile(vals, 25))
            q3 = float(np.percentile(vals, 75))
            scale = (q3 - q1) / 1.349
            if scale <= 1e-12:
                scale = float(np.std(vals)) or 1.0
            rows.append({"feature": feat, "median": med, "scale": scale})
        return rows

    def explain(
        self,
        record: Mapping[str, Any],
        transformed_vib: Mapping[str, float],
        top_k: int = 3,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (top_k vibration_deviations in model space, operating_context_changes in original units)."""
        vib_devs = []
        for prof in self.vib_profile:
            feat = prof["feature"]
            obs_model_space = float(transformed_vib[feat])
            z = (obs_model_space - prof["median"]) / prof["scale"]
            direction = (
                "Above 3V reference"
                if obs_model_space > prof["median"]
                else ("Below 3V reference" if obs_model_space < prof["median"] else "At 3V reference median")
            )
            vib_devs.append({
                "feature": feat,
                "feature_category": "vibration_mechanical",
                "feature_space": "log1p" if (self.log_band_power and feat in BAND_POWER_FEATURES) else "original",
                "observed_value": obs_model_space,
                "reference_median": prof["median"],
                "robust_z": float(z),
                "abs_robust_z": float(abs(z)),
                "direction": direction,
            })
        vib_devs.sort(key=lambda d: d["abs_robust_z"], reverse=True)

        op_devs = []
        for prof in self.op_profile:
            feat = prof["feature"]
            if feat not in record:
                continue
            obs_raw = _require_finite_float(record, feat)
            z = (obs_raw - prof["median"]) / prof["scale"]
            direction = (
                "Above 3V reference"
                if obs_raw > prof["median"]
                else ("Below 3V reference" if obs_raw < prof["median"] else "At 3V reference median")
            )
            op_devs.append({
                "feature": feat,
                "feature_category": "operating_context",
                "unit": OPERATING_UNITS.get(feat, ""),
                "observed_value": obs_raw,
                "reference_median": prof["median"],
                "robust_z": float(z),
                "abs_robust_z": float(abs(z)),
                "direction": direction,
            })
        op_devs.sort(key=lambda d: d["abs_robust_z"], reverse=True)

        return vib_devs[:top_k], op_devs


class ConditionAssessmentEngine:
    """
    Phase 8 end-to-end condition-assessment engine combining frozen Phase 7
    inference, regime awareness, persistence tracking, and separated explainability.
    """

    def __init__(
        self,
        bundle_path: Path | str = DEFAULT_BUNDLE_PATH,
        train_csv_path: Path | str = DEFAULT_TRAIN_DATA,
    ) -> None:
        self.inference = AnomalyInferenceService(bundle_path=bundle_path)
        self.tracker = PersistenceAlertTracker()
        self.explainer = SeparatedExplainer(
            vib_features=self.inference.features,
            log_band_power=self.inference.log_band_power,
            fit_recordings=self.inference.bundle["fit_recordings"],
            train_csv_path=train_csv_path,
        )
        self.calib_min = self._compute_calibration_min(train_csv_path)

    def _compute_calibration_min(self, train_csv_path: Path | str) -> float:
        """Compute minimum score observed in reference_calibration (no test data touched)."""
        df = pd.read_csv(train_csv_path)
        calib_recs = self.inference.bundle["calib_recordings"]
        calib_df = df[
            (df["phase"] == "01-Start 3V") & (df["recording"].isin(calib_recs))
        ]
        scores = [
            self.inference.score_window(row)["normality_score"]
            for row in calib_df.to_dict("records")
        ]
        return float(min(scores))

    def reset(self) -> None:
        """Reset persistence alert state between independent streams."""
        self.tracker.reset()

    def assess_window(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Assess one replay-shaped or synthetic window dict."""
        inf = self.inference.score_window(record)
        regime_info = detect_operating_regime(record)
        persistence = self.tracker.update(inf["is_anomalous"])
        category_info = classify_provisional_deviation_category(
            score=inf["normality_score"],
            threshold=inf["threshold"],
            calib_min=self.calib_min,
            persistence=persistence,
            regime_info=regime_info,
        )
        vib_devs, op_devs = self.explainer.explain(record, inf["transformed_features"])
        recommendations = build_recommendations(category_info, regime_info, vib_devs)

        return {
            "data_mode": record.get("data_mode", "unspecified"),
            "phase": record.get("phase"),
            "recording": record.get("recording"),
            "window_index": record.get("window_index"),
            "event_timestamp": record.get("event_timestamp", record.get("Date")),
            "model_name": inf["model_name"],
            "feature_group": inf["feature_group"],
            "normality_score": inf["normality_score"],
            "threshold": inf["threshold"],
            "calibration_min_anchor": self.calib_min,
            "score_margin": inf["score_margin"],
            "is_anomalous": inf["is_anomalous"],
            "prediction": inf["prediction"],
            "provisional_category": category_info["provisional_category"],
            "alert_interpretation": category_info["alert_interpretation"],
            "actionable_escalation": category_info["actionable_escalation"],
            "persistence": persistence,
            "operating_regime": regime_info,
            "vibration_deviations": vib_devs,
            "operating_context_changes": op_devs,
            "recommendations": recommendations,
        }
