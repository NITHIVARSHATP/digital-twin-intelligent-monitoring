"""
Dataset-grounded synthetic baselines and controlled deviation scenarios.

All reference baselines are derived strictly from FAIR_chrono_train.csv
(01-Start 3V and 02-Change 5V). FAIR_chrono_test.csv is never read.

Note: Scenarios represent controlled synthetic deviations for software testing,
NOT physically validated motor dynamics or verified fault classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CSV = (
    PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_chrono_train.csv"
)

NYQUIST_HZ = 25600.0  # 51,200 Hz / 2

BAND_POWER_FEATURES = (
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
)

VIBRATION_FEATURES = (
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    *BAND_POWER_FEATURES,
)

OPERATING_FEATURES = (
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
)

ALL_FEATURES = (*VIBRATION_FEATURES, *OPERATING_FEATURES)

SCENARIO_CATALOG: dict[str, dict[str, str]] = {
    "synthetic_3v_nominal": {
        "name": "Synthetic 3V Nominal Baseline",
        "description": "Small stochastic fluctuations around 01-Start 3V training medians.",
    },
    "synthetic_5v_nominal": {
        "name": "Synthetic 5V Nominal Baseline",
        "description": "Small stochastic fluctuations around 02-Change 5V training medians.",
    },
    "synthetic_3v_vibration_ramp": {
        "name": "Synthetic 3V Progressive Vibration Ramp",
        "description": (
            "Controlled synthetic increase in vibration_rms, vibration_peak_abs, and "
            "0-4 kHz band power under 3V conditions (not a verified physical fault)."
        ),
    },
    "synthetic_3v_transient_impulse": {
        "name": "Synthetic 3V Transient Impulse",
        "description": "Brief 2-window synthetic crest-factor/peak spike followed by return to 3V baseline.",
    },
    "synthetic_3v_to_5v_step": {
        "name": "Synthetic 3V-to-5V Operating Step",
        "description": "Controlled transition from 3V_BASELINE to 5V_BASELINE via intermediate voltages.",
    },
    "synthetic_low_power_dropout": {
        "name": "Synthetic Low-Power / Acquisition Dropout",
        "description": "Controlled drop of Voltage < 1.0 V and Current < 0.1 A to test low-power detection.",
    },
}


@dataclass(frozen=True)
class DatasetDerivedBaselines:
    """Training-derived medians, robust scales, and observed ranges."""

    medians_3v: dict[str, float]
    scales_3v: dict[str, float]
    medians_5v: dict[str, float]
    scales_5v: dict[str, float]
    bounds: dict[str, tuple[float, float]]


def _compute_stats(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    medians: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feat in ALL_FEATURES:
        vals = df[feat].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        scale = iqr / 1.349
        if scale <= 1e-12:
            scale = float(np.std(vals)) or 1e-3
        medians[feat] = med
        scales[feat] = scale
    return medians, scales


def load_dataset_baselines(train_csv_path: Path | str = DEFAULT_TRAIN_CSV) -> DatasetDerivedBaselines:
    """Compute 3V (01-Start 3V) and 5V (02-Change 5V) baselines from training CSV only."""
    df = pd.read_csv(train_csv_path)
    df_3v = df[df["phase"] == "01-Start 3V"]
    df_5v = df[df["phase"] == "02-Change 5V"]
    if df_3v.empty or df_5v.empty:
        raise ValueError("Training CSV missing 01-Start 3V or 02-Change 5V rows.")

    med_3v, sc_3v = _compute_stats(df_3v)
    med_5v, sc_5v = _compute_stats(df_5v)

    # Derive scenario bounds from observed training data (with small modelling margin
    # for controlled ramp/dropout tests; no temp_mot >= temp_amb assumption).
    bounds: dict[str, tuple[float, float]] = {
        "vibration_rms": (0.01, float(df["vibration_rms"].max()) * 2.0),
        "vibration_dominant_frequency_hz": (0.0, NYQUIST_HZ),
        "speed_rpm": (0.0, float(df["speed_rpm"].max()) * 1.2),
        "Voltage": (0.0, float(df["Voltage"].max()) * 1.2),
        "Current": (
            min(-0.25, float(df["Current"].min()) - 0.1),
            float(df["Current"].max()) * 1.2,
        ),
        "temp_mot": (
            float(df["temp_mot"].min()) - 2.0,
            float(df["temp_mot"].max()) + 5.0,
        ),
        "temp_amb": (
            float(df["temp_amb"].min()) - 2.0,
            float(df["temp_amb"].max()) + 2.0,
        ),
    }
    for bp in BAND_POWER_FEATURES:
        bounds[bp] = (0.0, float(df[bp].max()) * 5.0)

    return DatasetDerivedBaselines(
        medians_3v=med_3v,
        scales_3v=sc_3v,
        medians_5v=med_5v,
        scales_5v=sc_5v,
        bounds=bounds,
    )


def enforce_window_validity(values: dict[str, float], bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    """
    Enforce mathematical/schema validity on all 13 features:
      - vibration_rms >= 0.01
      - vibration_peak_abs >= vibration_rms
      - vibration_crest_factor = vibration_peak_abs / vibration_rms (>= 1.0)
      - band powers >= 0.0, frequency in [0, Nyquist], operating values within scenario bounds
    """
    out = dict(values)
    for feat, (lo, hi) in bounds.items():
        if feat in out:
            out[feat] = float(np.clip(out[feat], lo, hi))

    out["vibration_rms"] = max(0.01, float(out["vibration_rms"]))
    out["vibration_peak_abs"] = max(out["vibration_rms"], float(out["vibration_peak_abs"]))
    out["vibration_crest_factor"] = float(out["vibration_peak_abs"] / out["vibration_rms"])
    return out
