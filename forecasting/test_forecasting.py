"""Stage B unit & API tests for the Phase 12 short-horizon vibration forecaster."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from forecasting.dataset_builder import (
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    build_chronological_forecast_splits,
    build_lag_sequences,
)
from forecasting.forecast_service import ForecastService, evaluate_threshold_crossing
from forecasting.train_forecaster import BUNDLE_PATH, REPORT_PATH


def test_chronological_splits_zero_overlap_and_exact_counts() -> None:
    splits = build_chronological_forecast_splits()
    assert len(splits.train_recordings) == 241
    assert len(splits.val_recordings) == 60
    assert len(splits.test_recordings) == 76
    assert splits.overlap_train_val == 0
    assert splits.overlap_train_test == 0
    assert splits.overlap_val_test == 0

    # Strict chronological ordering between train, validation, and holdout test
    assert splits.train_df["_recording_datetime"].max() < splits.val_df["_recording_datetime"].min()
    assert splits.val_df["_recording_datetime"].max() < splits.test_df["_recording_datetime"].min()


def test_lag_sequences_have_no_cross_recording_leakage() -> None:
    splits = build_chronological_forecast_splits()
    for ds, expected_recs in [
        (build_lag_sequences(splits.train_df, "vibration_rms", DEFAULT_LOOKBACK, DEFAULT_HORIZON), 241),
        (build_lag_sequences(splits.val_df, "vibration_rms", DEFAULT_LOOKBACK, DEFAULT_HORIZON), 60),
        (build_lag_sequences(splits.test_df, "vibration_rms", DEFAULT_LOOKBACK, DEFAULT_HORIZON), 76),
    ]:
        # Each F.A.I.R. recording has 20 contiguous windows -> 20 - 10 - 5 + 1 = 6 sequences
        assert ds.n_recordings == expected_recs
        assert ds.n_sequences == expected_recs * 6
        assert ds.X.shape == (expected_recs * 6, DEFAULT_LOOKBACK)
        assert ds.y.shape == (expected_recs * 6, DEFAULT_HORIZON)
        # Every sequence anchor must be in [lookback-1, 19-horizon] = [9, 14]
        assert int(ds.anchor_indices.min()) == 9
        assert int(ds.anchor_indices.max()) == 14


def test_conservative_early_warning_semantics() -> None:
    # 1. All below threshold
    w_none = evaluate_threshold_crossing([0.8, 0.9], [0.7, 0.8], [0.9, 1.0], threshold=1.2)
    assert w_none["warning_level"] == "none"
    assert w_none["is_failure_prediction"] is False
    assert w_none["median_crossing_step"] is None
    assert w_none["lower_bound_crossing_step"] is None

    # 2. Only upper band overlaps
    w_ov = evaluate_threshold_crossing([1.0, 1.1], [0.8, 0.9], [1.1, 1.3], threshold=1.2)
    assert w_ov["warning_level"] == "uncertainty_overlap"
    assert w_ov["uncertainty_only_overlap"] is True
    assert w_ov["median_crossing_step"] is None

    # 3. Median crosses, lower bound does not
    w_med = evaluate_threshold_crossing([1.1, 1.3], [0.9, 1.0], [1.2, 1.6], threshold=1.2)
    assert w_med["warning_level"] == "median_crossing"
    assert w_med["median_crossing_step"] == 2
    assert w_med["lower_bound_crossing_step"] is None

    # 4. Conservative lower bound crosses
    w_low = evaluate_threshold_crossing([1.3, 1.5], [1.1, 1.25], [1.5, 1.8], threshold=1.2)
    assert w_low["warning_level"] == "lower_bound_crossing"
    assert w_low["lower_bound_crossing_step"] == 2
    assert w_low["is_failure_prediction"] is False


def test_saved_artifacts_match_deployment_gate() -> None:
    assert Path(BUNDLE_PATH).exists()
    assert Path(REPORT_PATH).exists()

    report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    assert report["is_rul_model"] is False
    assert set(report["target_features"]) == {"vibration_rms", "vibration_peak_abs"}

    for feat in report["target_features"]:
        fr = report["features"][feat]
        assert set(fr["models"].keys()) == {
            "persistence",
            "moving_average_3",
            "moving_average_5",
            "ridge",
            "hist_gradient_boosting",
        }
        base_mae = fr["models"]["persistence"]["validation"]["overall"]["mae"]
        base_rmse = fr["models"]["persistence"]["validation"]["overall"]["rmse"]
        sel = fr["selected_model"]
        if fr["beats_persistence_on_validation"]:
            assert sel != "persistence"
            assert fr["models"][sel]["validation"]["overall"]["mae"] < base_mae
            assert fr["models"][sel]["validation"]["overall"]["rmse"] < base_rmse
        else:
            assert sel == "persistence"


def test_forecast_service_and_fastapi_endpoints() -> None:
    svc = ForecastService(BUNDLE_PATH)
    info = svc.get_info()
    assert info["lookback_windows"] == 10
    assert info["horizon_windows"] == 5

    app = create_app()
    with TestClient(app) as tc:
        r_info = tc.get("/api/v1/forecast/info")
        assert r_info.status_code == 200
        assert r_info.json()["is_rul_model"] is False

        # Direct predict with valid 10-window input
        obs = [0.85, 0.86, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]
        r_pred = tc.post(
            "/api/v1/forecast/predict",
            json={"feature": "vibration_rms", "observations": obs},
        )
        assert r_pred.status_code == 200, r_pred.text
        data = r_pred.json()
        assert data["is_rul_prediction"] is False
        assert data["horizon_steps"] == [1, 2, 3, 4, 5]
        assert len(data["predicted"]) == 5
        assert len(data["lower_band"]) == 5
        assert len(data["upper_band"]) == 5
        assert data["early_warning"]["is_failure_prediction"] is False

        # Too-short observation sequence -> 422
        r_short = tc.post(
            "/api/v1/forecast/predict",
            json={"feature": "vibration_rms", "observations": [0.8, 0.9]},
        )
        assert r_short.status_code == 422

        # Stream-backed forecast: < 10 windows -> 422, >= 10 windows -> 200
        tc.post("/api/v1/streams", json={"stream_id": "fcst-s1", "data_mode": "synthetic_controlled"})
        base_win = {
            "vibration_rms": 0.9,
            "vibration_peak_abs": 3.5,
            "vibration_crest_factor": 3.8,
            "vibration_dominant_frequency_hz": 12000.0,
            "vibration_band_power_0_4000_hz": 0.25,
            "vibration_band_power_4000_8000_hz": 0.08,
            "vibration_band_power_8000_16000_hz": 0.35,
            "vibration_band_power_16000_25600_hz": 0.05,
            "speed_rpm": 7900.0,
            "Current": 1.6,
            "Voltage": 3.0,
            "temp_mot": 26.0,
            "temp_amb": 21.8,
        }
        tc.post("/api/v1/streams/fcst-s1/assess", json=base_win)
        assert tc.get("/api/v1/streams/fcst-s1/forecast?feature=vibration_rms").status_code == 422

        for _ in range(9):
            tc.post("/api/v1/streams/fcst-s1/assess", json=base_win)
        r_sf = tc.get("/api/v1/streams/fcst-s1/forecast?feature=vibration_peak_abs")
        assert r_sf.status_code == 200, r_sf.text
        sf = r_sf.json()
        assert sf["feature"] == "vibration_peak_abs"
        assert sf["model_name"] == "moving_average_5"
        assert sf["beats_persistence_on_validation"] is True
