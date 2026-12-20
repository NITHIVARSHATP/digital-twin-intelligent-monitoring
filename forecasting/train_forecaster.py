"""
Train, evaluate, and save Phase 12 short-horizon vibration forecasters.

Compares:
  1. persistence (baseline: y_hat_{t+h} = y_t)
  2. moving_average_3 (mean of last 3 windows)
  3. moving_average_5 (mean of last 5 windows)
  4. ridge (StandardScaler fit on train only + multi-output Ridge)
  5. hist_gradient_boosting (MultiOutputRegressor(HistGradientBoostingRegressor))

Uncertainty bands:
  Empirical 10th/90th percentile residual quantiles per horizon step computed
  strictly from VALIDATION residuals (target ~80% nominal coverage).
  Coverage is evaluated independently on the untouched Phase 4 holdout.

Note: This is short-horizon vibration trend forecasting (0.5 s ahead),
      NOT Remaining Useful Life (RUL) or physical failure prediction.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forecasting.dataset_builder import (
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    TARGET_FEATURES,
    build_chronological_forecast_splits,
    build_lag_sequences,
)


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "forecast_bundle.joblib"
REPORT_PATH = ARTIFACTS_DIR / "forecast_evaluation_report.json"

RESIDUAL_LOWER_Q = 0.10
RESIDUAL_UPPER_Q = 0.90


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute per-horizon (h=1..H) and overall MAE, RMSE, and sMAPE."""
    err = y_pred - y_true
    abs_err = np.abs(err)
    sq_err = err ** 2
    denom = np.abs(y_true) + np.abs(y_pred)
    smape_elem = np.where(denom > 1e-12, 200.0 * abs_err / denom, 0.0)

    horizon = y_true.shape[1]
    per_horizon = []
    for h in range(horizon):
        per_horizon.append(
            {
                "horizon_step": h + 1,
                "mae": float(np.mean(abs_err[:, h])),
                "rmse": float(np.sqrt(np.mean(sq_err[:, h]))),
                "smape_pct": float(np.mean(smape_elem[:, h])),
            }
        )

    return {
        "overall": {
            "mae": float(np.mean(abs_err)),
            "rmse": float(np.sqrt(np.mean(sq_err))),
            "smape_pct": float(np.mean(smape_elem)),
        },
        "per_horizon": per_horizon,
    }


def _skill_vs_baseline(metrics: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    """Positive skill % means lower error than persistence baseline."""
    b_mae = baseline["overall"]["mae"]
    b_rmse = baseline["overall"]["rmse"]
    m_mae = metrics["overall"]["mae"]
    m_rmse = metrics["overall"]["rmse"]
    return {
        "mae_delta": float(m_mae - b_mae),
        "rmse_delta": float(m_rmse - b_rmse),
        "mae_skill_pct": float(100.0 * (b_mae - m_mae) / b_mae) if b_mae > 1e-12 else 0.0,
        "rmse_skill_pct": float(100.0 * (b_rmse - m_rmse) / b_rmse) if b_rmse > 1e-12 else 0.0,
    }


def predict_model(model_name: str, model_obj: Any, X: np.ndarray, horizon: int) -> np.ndarray:
    if model_name == "persistence":
        return np.repeat(X[:, -1:], horizon, axis=1)
    if model_name == "moving_average_3":
        mean_val = np.mean(X[:, -3:], axis=1, keepdims=True)
        return np.repeat(mean_val, horizon, axis=1)
    if model_name == "moving_average_5":
        mean_val = np.mean(X[:, -5:], axis=1, keepdims=True)
        return np.repeat(mean_val, horizon, axis=1)
    return np.asarray(model_obj.predict(X), dtype=np.float64)


def train_and_evaluate(
    train_csv_path: Path | str = DEFAULT_TRAIN_CSV,
    test_csv_path: Path | str = DEFAULT_TEST_CSV,
    lookback: int = DEFAULT_LOOKBACK,
    horizon: int = DEFAULT_HORIZON,
    val_fraction: float = 0.20,
    save_artifacts: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    splits = build_chronological_forecast_splits(
        train_csv_path=train_csv_path,
        test_csv_path=test_csv_path,
        val_fraction=val_fraction,
    )

    ref_3v_train = splits.train_df[splits.train_df["phase"] == "01-Start 3V"]
    if ref_3v_train.empty:
        raise ValueError("No '01-Start 3V' recordings found in training split for threshold derivation.")

    feature_reports: dict[str, Any] = {}
    bundle_features: dict[str, Any] = {}

    for feature in TARGET_FEATURES:
        tr_ds = build_lag_sequences(splits.train_df, feature, lookback=lookback, horizon=horizon)
        va_ds = build_lag_sequences(splits.val_df, feature, lookback=lookback, horizon=horizon)
        te_ds = build_lag_sequences(splits.test_df, feature, lookback=lookback, horizon=horizon)

        # Investigation threshold strictly from 01-Start 3V training data (not failure limit)
        ref_vals = ref_3v_train[feature].to_numpy(dtype=np.float64)
        inv_p95 = float(np.percentile(ref_vals, 95))
        inv_p99 = float(np.percentile(ref_vals, 99))

        candidates: dict[str, Any] = {
            "persistence": None,
            "moving_average_3": None,
            "moving_average_5": None,
            "ridge": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=1.0, random_state=42)),
                ]
            ),
            "hist_gradient_boosting": MultiOutputRegressor(
                HistGradientBoostingRegressor(
                    max_iter=200,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=42,
                )
            ),
        }

        val_metrics_all: dict[str, Any] = {}
        test_metrics_all: dict[str, Any] = {}
        val_preds_all: dict[str, np.ndarray] = {}
        test_preds_all: dict[str, np.ndarray] = {}

        for name, model_obj in candidates.items():
            if model_obj is not None:
                model_obj.fit(tr_ds.X, tr_ds.y)
            val_pred = predict_model(name, model_obj, va_ds.X, horizon)
            test_pred = predict_model(name, model_obj, te_ds.X, horizon)
            val_preds_all[name] = val_pred
            test_preds_all[name] = test_pred
            val_metrics_all[name] = _compute_metrics(va_ds.y, val_pred)
            test_metrics_all[name] = _compute_metrics(te_ds.y, test_pred)

        base_val = val_metrics_all["persistence"]
        base_test = test_metrics_all["persistence"]

        model_comparison: dict[str, Any] = {}
        for name in candidates:
            model_comparison[name] = {
                "validation": val_metrics_all[name],
                "validation_skill_vs_persistence": _skill_vs_baseline(val_metrics_all[name], base_val),
                "holdout_test": test_metrics_all[name],
                "holdout_skill_vs_persistence": _skill_vs_baseline(test_metrics_all[name], base_test),
            }

        # Strict deployment gate: candidate must beat persistence on BOTH validation MAE & RMSE
        eligible = [
            name
            for name in candidates
            if name != "persistence"
            and val_metrics_all[name]["overall"]["mae"] < base_val["overall"]["mae"]
            and val_metrics_all[name]["overall"]["rmse"] < base_val["overall"]["rmse"]
        ]

        if eligible:
            selected_name = min(eligible, key=lambda n: val_metrics_all[n]["overall"]["mae"])
            beats_persistence = True
            selection_reason = (
                f"Selected '{selected_name}' because it outperformed the persistence baseline "
                f"on validation overall MAE ({val_metrics_all[selected_name]['overall']['mae']:.6f} vs "
                f"{base_val['overall']['mae']:.6f}) and RMSE "
                f"({val_metrics_all[selected_name]['overall']['rmse']:.6f} vs "
                f"{base_val['overall']['rmse']:.6f})."
            )
        else:
            selected_name = "persistence"
            beats_persistence = False
            selection_reason = (
                "No candidate model outperformed the persistence baseline on both validation MAE "
                "and RMSE. Retaining persistence baseline transparently as the reference forecast."
            )

        # Empirical residual intervals derived strictly from VALIDATION residuals
        val_residuals = va_ds.y - val_preds_all[selected_name]
        lower_q = np.quantile(val_residuals, RESIDUAL_LOWER_Q, axis=0)
        upper_q = np.quantile(val_residuals, RESIDUAL_UPPER_Q, axis=0)

        holdout_lower = test_preds_all[selected_name] + lower_q
        holdout_upper = test_preds_all[selected_name] + upper_q
        in_band = (te_ds.y >= holdout_lower) & (te_ds.y <= holdout_upper)
        coverage_per_h = [float(np.mean(in_band[:, h]) * 100.0) for h in range(horizon)]
        coverage_overall = float(np.mean(in_band) * 100.0)

        feature_reports[feature] = {
            "feature": feature,
            "lookback": lookback,
            "horizon": horizon,
            "sequence_counts": {
                "train": {"recordings": tr_ds.n_recordings, "sequences": tr_ds.n_sequences},
                "validation": {"recordings": va_ds.n_recordings, "sequences": va_ds.n_sequences},
                "holdout_test": {"recordings": te_ds.n_recordings, "sequences": te_ds.n_sequences},
            },
            "selected_model": selected_name,
            "beats_persistence_on_validation": beats_persistence,
            "selection_reason": selection_reason,
            "models": model_comparison,
            "uncertainty": {
                "method": "empirical_validation_residual_quantiles",
                "lower_quantile": RESIDUAL_LOWER_Q,
                "upper_quantile": RESIDUAL_UPPER_Q,
                "nominal_coverage_pct": float((RESIDUAL_UPPER_Q - RESIDUAL_LOWER_Q) * 100.0),
                "residual_lower_offsets": [float(v) for v in lower_q],
                "residual_upper_offsets": [float(v) for v in upper_q],
                "holdout_coverage_overall_pct": coverage_overall,
                "holdout_coverage_per_horizon_pct": coverage_per_h,
            },
            "investigation_thresholds_3v_train": {
                "p95": inv_p95,
                "p99": inv_p99,
                "source": "01-Start 3V recordings within training split only (not a failure limit)",
            },
        }

        bundle_features[feature] = {
            "selected_model_name": selected_name,
            "model": candidates[selected_name],
            "beats_persistence_on_validation": beats_persistence,
            "residual_lower_offsets": lower_q.astype(np.float64),
            "residual_upper_offsets": upper_q.astype(np.float64),
            "investigation_threshold_p95": inv_p95,
            "investigation_threshold_p99": inv_p99,
            "metrics_summary": model_comparison[selected_name],
            "holdout_coverage_overall_pct": coverage_overall,
        }

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
        },
        "lookback_windows": lookback,
        "horizon_windows": horizon,
        "window_duration_ms": 100,
        "horizon_duration_seconds": horizon * 0.1,
        "is_rul_model": False,
        "target_features": list(TARGET_FEATURES),
        "split_summary": {
            "train_recordings": len(splits.train_recordings),
            "validation_recordings": len(splits.val_recordings),
            "holdout_test_recordings": len(splits.test_recordings),
            "overlap_train_val": splits.overlap_train_val,
            "overlap_train_test": splits.overlap_train_test,
            "overlap_val_test": splits.overlap_val_test,
            "train_date_range": [
                str(splits.train_df["_recording_datetime"].min()),
                str(splits.train_df["_recording_datetime"].max()),
            ],
            "validation_date_range": [
                str(splits.val_df["_recording_datetime"].min()),
                str(splits.val_df["_recording_datetime"].max()),
            ],
            "holdout_test_date_range": [
                str(splits.test_df["_recording_datetime"].min()),
                str(splits.test_df["_recording_datetime"].max()),
            ],
            "holdout_phases": sorted(splits.test_df["phase"].astype(str).unique().tolist()),
        },
        "features": feature_reports,
        "limitations": [
            "Short-horizon vibration trend forecasting only (0.5 s ahead), NOT Remaining Useful Life (RUL).",
            "Does not forecast step-constant recording-level features (speed_rpm, Current, Voltage, temp_mot, temp_amb) at 100 ms resolution.",
            "Vibration amplitudes remain in uncalibrated stored dataset units.",
            "Single-motor dataset; Phase 4 holdout reflects distribution shift under 5V operation.",
        ],
    }

    bundle = {
        "lookback_windows": lookback,
        "horizon_windows": horizon,
        "target_features": list(TARGET_FEATURES),
        "features": bundle_features,
        "report": report,
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, BUNDLE_PATH)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return bundle, report


if __name__ == "__main__":
    _, eval_report = train_and_evaluate(save_artifacts=True)
    print(json.dumps(eval_report, indent=2))
