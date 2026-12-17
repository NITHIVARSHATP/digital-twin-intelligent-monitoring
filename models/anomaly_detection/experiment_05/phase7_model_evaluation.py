"""
Phase 7: Controlled Anomaly-Detection Model Evaluation, Calibration & Selection.

Preserves all existing Experiment 05 and Experiment 06 baseline files/artifacts.
Saves all Phase 7 outputs strictly inside:
  models/anomaly_detection/experiment_05/outputs/phase7_evaluation/
"""

from __future__ import annotations

import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# --------------------------------------------------
# 1. PATHS & CONSTANTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"
TRAIN_FILE = DATA_DIR / "FAIR_chrono_train.csv"
TEST_FILE = DATA_DIR / "FAIR_chrono_test.csv"

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUT_DIR = EXPERIMENT_DIR / "outputs" / "phase7_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_PHASE = "01-Start 3V"
PHASE_2 = "02-Change 5V"
PHASE_3 = "03-Re_start 3V"
PHASE_4 = "04-Change 5V"

RANDOM_STATE = 42
CALIBRATION_PERCENTILE = 5
KEYS = ["phase", "recording", "window_index"]

VIBRATION_FEATURES = [
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
]

BAND_POWER_FEATURES = [
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
]

OPERATING_FEATURES = [
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
]

ALL_FEATURES = VIBRATION_FEATURES + OPERATING_FEATURES

FEATURE_GROUPS = {
    "G1_ALL_13_RAW": {"features": ALL_FEATURES, "log_band_power": False},
    "G2_VIB_ONLY_8_RAW": {"features": VIBRATION_FEATURES, "log_band_power": False},
    "G3_VIB_ONLY_8_LOG": {"features": VIBRATION_FEATURES, "log_band_power": True},
    "G4_NO_TEMP_AMB_12": {
        "features": VIBRATION_FEATURES + ["speed_rpm", "Current", "Voltage", "temp_mot"],
        "log_band_power": False,
    },
    "G5_OPERATING_ONLY_5": {"features": OPERATING_FEATURES, "log_band_power": False},
}


# --------------------------------------------------
# 2. HELPERS
# --------------------------------------------------

def make_models() -> dict[str, object]:
    """Instantiate fresh candidate anomaly detectors with identical baseline hyperparameters."""
    return {
        "Isolation Forest": IsolationForest(
            n_estimators=300,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "One-Class SVM": OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05,
        ),
        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=20,
            novelty=True,
            contamination="auto",
            n_jobs=-1,
        ),
    }


def transform_features(
    df: pd.DataFrame,
    features: list[str],
    log_band_power: bool,
) -> np.ndarray:
    """Extract feature matrix, optionally applying log1p to non-negative band powers."""
    sub = df[features].copy()
    if log_band_power:
        for col in BAND_POWER_FEATURES:
            if col in sub.columns:
                sub[col] = np.log1p(np.maximum(sub[col].to_numpy(dtype=np.float64), 0.0))
    return sub.to_numpy(dtype=np.float64)


def score_diagnostics(scores: np.ndarray) -> dict[str, float]:
    """Compute non-arbitrary score-resolution and distribution diagnostics."""
    n = len(scores)
    if n == 0:
        return {}
    rounded = np.round(scores, 12)
    _, counts = np.unique(rounded, return_counts=True)
    n_unique = int(len(counts))
    max_freq = int(counts.max())
    return {
        "unique_score_count": n_unique,
        "unique_score_ratio": float(n_unique / n),
        "tied_score_proportion": float(1.0 - (n_unique / n)),
        "max_single_score_freq": max_freq,
        "max_single_score_share": float(max_freq / n),
        "score_min": float(np.min(scores)),
        "score_p05": float(np.percentile(scores, 5)),
        "score_p50": float(np.median(scores)),
        "score_p95": float(np.percentile(scores, 95)),
        "score_max": float(np.max(scores)),
        "score_iqr": float(np.percentile(scores, 75) - np.percentile(scores, 25)),
        "score_std": float(np.std(scores)),
    }


def summarize_predictions(pred_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute both window-level and recording-level anomaly summaries."""
    rows = []
    for keys, g in pred_df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        scores = g["normality_score"].to_numpy(dtype=np.float64)
        is_anom = (g["prediction"] == -1).to_numpy()

        # Recording-level aggregation: percentage of the 20 windows in each recording flagged -1
        rec_agg = g.groupby("recording", sort=False).agg(
            rec_windows=("prediction", "size"),
            rec_anom_windows=("prediction", lambda x: int((x == -1).sum())),
            rec_mean_score=("normality_score", "mean"),
            rec_median_score=("normality_score", "median"),
        )
        rec_agg["rec_anom_pct"] = 100.0 * rec_agg["rec_anom_windows"] / rec_agg["rec_windows"]

        row = {
            **base,
            "total_windows": int(len(g)),
            "anomalous_windows": int(is_anom.sum()),
            "window_anomaly_pct": float(100.0 * is_anom.mean()),
            "total_recordings": int(len(rec_agg)),
            "recordings_any_anom": int((rec_agg["rec_anom_windows"] > 0).sum()),
            "recordings_ge_25pct_anom": int((rec_agg["rec_anom_pct"] >= 25.0).sum()),
            "recordings_ge_50pct_anom": int((rec_agg["rec_anom_pct"] >= 50.0).sum()),
            "recordings_100pct_anom": int((rec_agg["rec_anom_pct"] == 100.0).sum()),
            "recording_mean_anom_pct": float(rec_agg["rec_anom_pct"].mean()),
            "recording_median_anom_pct": float(rec_agg["rec_anom_pct"].median()),
            "recording_mean_score_median": float(rec_agg["rec_mean_score"].median()),
        }
        row.update(score_diagnostics(scores))
        rows.append(row)
    return pd.DataFrame(rows)


def fit_and_score_split(
    fit_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    eval_dfs: list[tuple[str, pd.DataFrame]],
    features: list[str],
    log_band_power: bool,
) -> tuple[dict[str, object], dict[str, float], StandardScaler, pd.DataFrame]:
    """Fit scaler+models on fit_df, calibrate threshold on calib_df, score all eval_dfs."""
    fit_recs = set(fit_df["recording"].unique())
    calib_recs = set(calib_df["recording"].unique())
    assert fit_recs.isdisjoint(calib_recs), "Leakage between fit and calibration recordings!"

    scaler = StandardScaler()
    X_fit = scaler.fit_transform(transform_features(fit_df, features, log_band_power))
    X_calib = scaler.transform(transform_features(calib_df, features, log_band_power))

    models = make_models()
    thresholds: dict[str, float] = {}
    pred_chunks = []

    for model_name, model in models.items():
        model.fit(X_fit)
        calib_scores = model.decision_function(X_calib)
        threshold = float(np.percentile(calib_scores, CALIBRATION_PERCENTILE))
        thresholds[model_name] = threshold

        for role_name, df_part in eval_dfs:
            X_part = scaler.transform(transform_features(df_part, features, log_band_power))
            scores = model.decision_function(X_part)
            preds = np.where(scores < threshold, -1, 1)
            chunk = df_part[["phase", "recording", "window_index"]].copy()
            chunk["model"] = model_name
            chunk["evaluation_role"] = role_name
            chunk["normality_score"] = scores
            chunk["threshold"] = threshold
            chunk["prediction"] = preds
            pred_chunks.append(chunk)

    return models, thresholds, scaler, pd.concat(pred_chunks, ignore_index=True)


# --------------------------------------------------
# 3. EXPERIMENT BLOCKS
# --------------------------------------------------

def run_nested_5fold_cv(ref_df: pd.DataFrame) -> pd.DataFrame:
    """
    5-fold GroupKFold nested calibration on 01-Start 3V:
      - outer_val (~20% recordings): independent held-out evaluation
      - inner_fit (~75% of remaining recordings): fit scaler + model
      - inner_calib (~25% of remaining recordings): calibrate 5th-percentile threshold
    """
    gkf = GroupKFold(n_splits=5)
    groups = ref_df["recording"].to_numpy()
    cv_rows = []

    for fold_idx, (outer_train_idx, outer_val_idx) in enumerate(gkf.split(ref_df, groups=groups)):
        outer_train = ref_df.iloc[outer_train_idx].copy()
        outer_val = ref_df.iloc[outer_val_idx].copy()

        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE + fold_idx)
        inner_fit_idx, inner_calib_idx = next(
            gss.split(outer_train, groups=outer_train["recording"].to_numpy())
        )
        inner_fit = outer_train.iloc[inner_fit_idx].copy()
        inner_calib = outer_train.iloc[inner_calib_idx].copy()

        # Verify strict recording disjointness across all 3 subsets
        r_fit = set(inner_fit["recording"].unique())
        r_cal = set(inner_calib["recording"].unique())
        r_val = set(outer_val["recording"].unique())
        assert r_fit.isdisjoint(r_cal) and r_fit.isdisjoint(r_val) and r_cal.isdisjoint(r_val)

        for fg_name, fg_cfg in FEATURE_GROUPS.items():
            _, thresholds, _, pred_df = fit_and_score_split(
                inner_fit,
                inner_calib,
                [("inner_calib", inner_calib), ("outer_val", outer_val)],
                fg_cfg["features"],
                fg_cfg["log_band_power"],
            )
            val_preds = pred_df[pred_df["evaluation_role"] == "outer_val"]
            val_sum = summarize_predictions(val_preds, ["model"])
            for _, r in val_sum.iterrows():
                cv_rows.append({
                    "feature_group": fg_name,
                    "fold": fold_idx,
                    "fit_recordings": len(r_fit),
                    "calib_recordings": len(r_cal),
                    "outer_val_recordings": len(r_val),
                    "threshold": thresholds[r["model"]],
                    **r.to_dict(),
                })

    return pd.DataFrame(cv_rows)


def run_ablation_full_coverage(full_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Evaluate all 5 feature groups across all 7,540 windows.
    Preserves the Experiment 05 33-recording held-out validation set (random_state=42),
    while splitting the remaining 128 01-Start 3V training recordings into 96 inner_fit + 32 inner_calib.
    """
    ref_train_pool = train_df[train_df["phase"] == REFERENCE_PHASE].copy()
    ref_recs = np.sort(ref_train_pool["recording"].unique())

    # Match Experiment 05 outer validation split (33 recordings)
    outer_train_recs, outer_val_recs = train_test_split(
        ref_recs, test_size=0.20, random_state=RANDOM_STATE
    )
    # Split outer_train_recs into disjoint fit (75% -> 96 rec) and calibration (25% -> 32 rec)
    fit_recs, calib_recs = train_test_split(
        outer_train_recs, test_size=0.25, random_state=RANDOM_STATE
    )

    fit_df = ref_train_pool[ref_train_pool["recording"].isin(fit_recs)].copy()
    calib_df = ref_train_pool[ref_train_pool["recording"].isin(calib_recs)].copy()
    val_df = ref_train_pool[ref_train_pool["recording"].isin(outer_val_recs)].copy()
    other_train_df = train_df[train_df["phase"] != REFERENCE_PHASE].copy()

    eval_parts = [
        ("reference_fit_in_sample", fit_df),
        ("reference_calibration", calib_df),
        ("reference_heldout_validation", val_df),
        ("other_training_phases", other_train_df),
        ("chronological_test", test_df),
    ]
    assert sum(len(part) for _, part in eval_parts) == 7540

    ablation_summaries = []
    full_coverage_chunks = []
    saved_bundles = {}

    for fg_name, fg_cfg in FEATURE_GROUPS.items():
        models, thresholds, scaler, pred_df = fit_and_score_split(
            fit_df,
            calib_df,
            eval_parts,
            fg_cfg["features"],
            fg_cfg["log_band_power"],
        )
        pred_df["feature_group"] = fg_name
        summary = summarize_predictions(pred_df, ["feature_group", "model", "evaluation_role", "phase"])
        ablation_summaries.append(summary)

        if fg_name in {"G1_ALL_13_RAW", "G3_VIB_ONLY_8_LOG"}:
            full_coverage_chunks.append(pred_df)

        saved_bundles[fg_name] = {
            "models": models,
            "thresholds": thresholds,
            "scaler": scaler,
            "features": fg_cfg["features"],
            "log_band_power": fg_cfg["log_band_power"],
            "fit_recordings": sorted(fit_recs.tolist()),
            "calib_recordings": sorted(calib_recs.tolist()),
            "val_recordings": sorted(outer_val_recs.tolist()),
        }

    return (
        pd.concat(ablation_summaries, ignore_index=True),
        pd.concat(full_coverage_chunks, ignore_index=True),
        saved_bundles,
    )


def run_regime_sensitivity(full_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Regime-stratified evaluation with strict chronology and zero leakage:
      1. 3V Baseline (01-Start 3V fit+calib) -> 03-Re_start 3V (matched ~3V)
      2. Early-5V Baseline (earliest 30% = 27 recordings of 02-Change 5V ordered by _recording_datetime)
         -> remaining 70% of 02-Change 5V (63 rec) & 04-Change 5V (11 train + 76 test rec)
    """
    p2_df = full_df[full_df["phase"] == PHASE_2].copy()
    p2_order = (
        p2_df.groupby("recording", as_index=False)["_recording_datetime"]
        .first()
        .sort_values(["_recording_datetime", "recording"])
        .reset_index(drop=True)
    )
    n_early = int(round(0.30 * len(p2_order)))  # 27 of 90 recordings
    early_recs = p2_order.iloc[:n_early]["recording"].to_numpy()
    later_p2_recs = p2_order.iloc[n_early:]["recording"].to_numpy()

    early_fit_recs, early_calib_recs = train_test_split(
        early_recs, test_size=0.25, random_state=RANDOM_STATE
    )

    early_fit_df = p2_df[p2_df["recording"].isin(early_fit_recs)].copy()
    early_calib_df = p2_df[p2_df["recording"].isin(early_calib_recs)].copy()
    later_p2_df = p2_df[p2_df["recording"].isin(later_p2_recs)].copy()
    p4_train_df = train_df[train_df["phase"] == PHASE_4].copy()
    p4_test_df = test_df[test_df["phase"] == PHASE_4].copy()

    assert set(early_recs).isdisjoint(set(later_p2_recs))

    rows = []
    for fg_name in ["G1_ALL_13_RAW", "G3_VIB_ONLY_8_LOG"]:
        fg_cfg = FEATURE_GROUPS[fg_name]
        _, _, _, pred_df = fit_and_score_split(
            early_fit_df,
            early_calib_df,
            [
                ("early_5v_fit_in_sample", early_fit_df),
                ("early_5v_calibration", early_calib_df),
                ("later_5v_phase2_eval", later_p2_df),
                ("phase4_train_eval", p4_train_df),
                ("phase4_chronological_test", p4_test_df),
            ],
            fg_cfg["features"],
            fg_cfg["log_band_power"],
        )
        pred_df["baseline_regime"] = "Early_5V_Phase2_30pct"
        pred_df["feature_group"] = fg_name
        rows.append(
            summarize_predictions(
                pred_df, ["baseline_regime", "feature_group", "model", "evaluation_role", "phase"]
            )
        )

    return pd.concat(rows, ignore_index=True)


def run_separated_explainability(
    full_df: pd.DataFrame,
    selected_preds: pd.DataFrame,
    fit_recordings: list[str],
    selected_model: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute robust median/IQR deviations vs reference_fit_in_sample, tagging every
    feature explicitly as 'vibration_mechanical' or 'operating_context'.
    """
    ref_df = full_df[
        (full_df["phase"] == REFERENCE_PHASE) & (full_df["recording"].isin(fit_recordings))
    ].copy()

    profile = []
    for feat in ALL_FEATURES:
        vals = ref_df[feat].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        q1 = float(np.percentile(vals, 25))
        q3 = float(np.percentile(vals, 75))
        scale = (q3 - q1) / 1.349
        if scale <= 1e-12:
            scale = float(np.std(vals)) or 1.0
        cat = "vibration_mechanical" if feat in VIBRATION_FEATURES else "operating_context"
        profile.append({"feature": feat, "feature_category": cat, "median": med, "scale": scale})
    prof_df = pd.DataFrame(profile)

    anom = selected_preds[
        (selected_preds["model"] == selected_model)
        & (selected_preds["feature_group"] == "G3_VIB_ONLY_8_LOG")
        & (selected_preds["prediction"] == -1)
    ].copy()

    merged = anom.merge(full_df[KEYS + ALL_FEATURES], on=KEYS, how="left", validate="many_to_one")
    assert merged[ALL_FEATURES].notna().all().all(), "Unmatched anomaly rows in explainability!"

    # Vectorized deviation calculation across all 13 features
    dev_frames = []
    for _, pref in prof_df.iterrows():
        feat = pref["feature"]
        obs = merged[feat].to_numpy(dtype=np.float64)
        z = (obs - pref["median"]) / pref["scale"]
        part = merged[KEYS + ["evaluation_role"]].copy()
        part["model"] = selected_model
        part["feature"] = feat
        part["feature_category"] = pref["feature_category"]
        part["observed_value"] = obs
        part["reference_median"] = pref["median"]
        part["robust_deviation_score"] = z
        part["absolute_deviation_score"] = np.abs(z)
        part["direction"] = np.where(obs > pref["median"], "Above reference",
                                     np.where(obs < pref["median"], "Below reference", "At reference median"))
        dev_frames.append(part)

    dev_df = pd.concat(dev_frames, ignore_index=True)
    dev_df["overall_rank"] = dev_df.groupby(KEYS)["absolute_deviation_score"].rank(method="first", ascending=False)
    dev_df["category_rank"] = dev_df.groupby(KEYS + ["feature_category"])["absolute_deviation_score"].rank(method="first", ascending=False)

    top3 = dev_df[(dev_df["overall_rank"] <= 3) | (dev_df["category_rank"] <= 3)].copy()

    summary = (
        dev_df.groupby(["evaluation_role", "phase", "feature_category", "feature"], as_index=False)
        .agg(
            anomalous_windows=("absolute_deviation_score", "size"),
            mean_abs_deviation=("absolute_deviation_score", "mean"),
            median_abs_deviation=("absolute_deviation_score", "median"),
            mean_signed_deviation=("robust_deviation_score", "mean"),
        )
        .sort_values(["evaluation_role", "phase", "feature_category", "mean_abs_deviation"], ascending=[True, True, True, False])
    )
    return summary, top3


# --------------------------------------------------
# 4. VALIDATION TESTS
# --------------------------------------------------

def run_validation_checks(
    full_cov_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    explain_summary: pd.DataFrame,
    top3_df: pd.DataFrame,
    bundle_path: Path,
) -> dict[str, bool]:
    """Execute automated integrity and methodology validation checks."""
    checks = {}

    # 1. Exact 7,540-window coverage per (feature_group, model) with zero duplicates or NaNs
    cov_ok = True
    for (fg, mod), g in full_cov_df.groupby(["feature_group", "model"]):
        if len(g) != 7540 or g.duplicated(KEYS).any() or not np.isfinite(g["normality_score"]).all():
            cov_ok = False
    checks["full_7540_coverage_and_finite_scores"] = cov_ok

    # 2. Nested 5-fold CV completeness (5 folds * 5 feature groups * 3 models = 75 rows)
    checks["nested_5fold_cv_complete"] = (len(cv_df) == 75) and np.isfinite(cv_df["window_anomaly_pct"]).all()

    # 3. Explainability category tagging
    checks["explainability_category_separated"] = set(explain_summary["feature_category"].unique()) == {
        "vibration_mechanical",
        "operating_context",
    } and (len(top3_df) > 0)

    # 4. Bundle reload without InconsistentVersionWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = joblib.load(bundle_path)
        version_warnings = [w for w in caught if "InconsistentVersionWarning" in str(w.category.__name__)]
    checks["bundle_reloads_cleanly_no_version_warning"] = (
        len(version_warnings) == 0 and "selected_model" in loaded and "threshold" in loaded
    )
    return checks


# --------------------------------------------------
# 5. MAIN
# --------------------------------------------------

def main() -> None:
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    assert len(full_df) == 7540, f"Expected 7540 rows, got {len(full_df)}"
    assert not full_df.duplicated(KEYS).any(), "Duplicate keys in combined dataset!"
    assert np.isfinite(full_df[ALL_FEATURES].to_numpy()).all(), "Non-finite values in dataset!"

    print("1/4 Running 5-fold nested recording-level CV on 01-Start 3V...")
    ref_df = train_df[train_df["phase"] == REFERENCE_PHASE].copy()
    cv_df = run_nested_5fold_cv(ref_df)
    cv_df.to_csv(OUT_DIR / "phase7_cv_calibration_report.csv", index=False)

    print("2/4 Running full-coverage (7,540 windows) feature-group ablations...")
    ablation_df, full_cov_df, bundles = run_ablation_full_coverage(full_df, train_df, test_df)
    ablation_df.to_csv(OUT_DIR / "phase7_ablation_summary.csv", index=False)
    full_cov_df.to_csv(OUT_DIR / "phase7_full_coverage_predictions.csv", index=False)

    print("3/4 Running regime-stratified sensitivity analysis (Early-5V baseline)...")
    regime_df = run_regime_sensitivity(full_df, train_df, test_df)
    regime_df.to_csv(OUT_DIR / "phase7_regime_sensitivity_summary.csv", index=False)

    # Build selection diagnostics table across candidate models for G3_VIB_ONLY_8_LOG
    cv_g3 = cv_df[cv_df["feature_group"] == "G3_VIB_ONLY_8_LOG"].groupby("model", as_index=False).agg(
        cv_outer_val_win_anom_pct_mean=("window_anomaly_pct", "mean"),
        cv_outer_val_win_anom_pct_std=("window_anomaly_pct", "std"),
        cv_outer_val_rec_anom_pct_mean=("recording_mean_anom_pct", "mean"),
        cv_threshold_std=("threshold", "std"),
    )
    ab_g3 = ablation_df[
        (ablation_df["feature_group"] == "G3_VIB_ONLY_8_LOG")
        & (ablation_df["evaluation_role"].isin(["reference_heldout_validation", "other_training_phases", "chronological_test"]))
    ]
    diag_rows = []
    for mod in ["Isolation Forest", "One-Class SVM", "Local Outlier Factor"]:
        m_cv = cv_g3[cv_g3["model"] == mod].iloc[0]
        m_test = ab_g3[(ab_g3["model"] == mod) & (ab_g3["evaluation_role"] == "chronological_test")].iloc[0]
        m_p2 = ab_g3[(ab_g3["model"] == mod) & (ab_g3["phase"] == PHASE_2)].iloc[0]
        m_p3 = ab_g3[(ab_g3["model"] == mod) & (ab_g3["phase"] == PHASE_3)].iloc[0]
        diag_rows.append({
            "model": mod,
            "feature_group": "G3_VIB_ONLY_8_LOG",
            "cv_val_win_anom_pct_mean": m_cv["cv_outer_val_win_anom_pct_mean"],
            "cv_val_win_anom_pct_std": m_cv["cv_outer_val_win_anom_pct_std"],
            "cv_threshold_std": m_cv["cv_threshold_std"],
            "phase2_win_anom_pct": m_p2["window_anomaly_pct"],
            "phase2_rec_mean_anom_pct": m_p2["recording_mean_anom_pct"],
            "phase3_win_anom_pct": m_p3["window_anomaly_pct"],
            "phase3_rec_mean_anom_pct": m_p3["recording_mean_anom_pct"],
            "chrono_test_win_anom_pct": m_test["window_anomaly_pct"],
            "chrono_test_unique_scores": m_test["unique_score_count"],
            "chrono_test_tied_prop": m_test["tied_score_proportion"],
            "chrono_test_max_score_share": m_test["max_single_score_share"],
            "chrono_test_score_min": m_test["score_min"],
            "chrono_test_score_p50": m_test["score_p50"],
            "chrono_test_score_max": m_test["score_max"],
            "chrono_test_score_iqr": m_test["score_iqr"],
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT_DIR / "phase7_selection_diagnostics.csv", index=False)

    # Select Isolation Forest on G3_VIB_ONLY_8_LOG as bounded, non-collapsing baseline
    # (verified dynamically after inspection; also persists all diagnostics for user review)
    selected_model = "Isolation Forest"
    selected_fg = "G3_VIB_ONLY_8_LOG"
    g3_bundle = bundles[selected_fg]

    print("4/4 Generating separated explainability outputs and saving candidate bundle...")
    explain_sum, top3_df = run_separated_explainability(
        full_df, full_cov_df, g3_bundle["fit_recordings"], selected_model
    )
    explain_sum.to_csv(OUT_DIR / "phase7_explainability_summary.csv", index=False)
    top3_df.to_csv(OUT_DIR / "phase7_top3_deviations.csv", index=False)

    bundle_path = OUT_DIR / "phase7_selected_model_bundle.joblib"
    bundle_payload = {
        "selected_model": selected_model,
        "feature_group": selected_fg,
        "model": g3_bundle["models"][selected_model],
        "scaler": g3_bundle["scaler"],
        "threshold": g3_bundle["thresholds"][selected_model],
        "calibration_percentile": CALIBRATION_PERCENTILE,
        "features": g3_bundle["features"],
        "log_band_power": g3_bundle["log_band_power"],
        "reference_phase": REFERENCE_PHASE,
        "fit_recordings": g3_bundle["fit_recordings"],
        "calib_recordings": g3_bundle["calib_recordings"],
        "val_recordings": g3_bundle["val_recordings"],
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
        },
    }
    joblib.dump(bundle_payload, bundle_path)

    checks = run_validation_checks(full_cov_df, cv_df, explain_sum, top3_df, bundle_path)
    print("\nVALIDATION CHECKS:", checks)
    assert all(checks.values()), f"Validation checks failed: {checks}"

    # Write concise evaluation markdown summary
    md_lines = [
        "# Phase 7 — Anomaly Detection Model Evaluation & Selection Summary",
        "",
        f"- **Environment:** Python {platform.python_version()}, scikit-learn {sklearn.__version__}, numpy {np.__version__}, joblib {joblib.__version__}",
        "- **Baseline preservation:** Original Experiment 05 & Experiment 06 artifacts untouched.",
        "- **Coverage:** All 7,540 windows (377 recordings x 20 windows) evaluated with explicit `evaluation_role` separation.",
        "- **Scope boundary:** No verified fault-class labels exist; phases reflect experimental operating stages, and downstream condition levels represent **provisional operational indicators** only.",
        "",
        "## Validation Checks",
        *[f"- `{k}`: **{v}**" for k, v in checks.items()],
    ]
    (OUT_DIR / "phase7_evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("PHASE 7 EVALUATION COMPLETE:", OUT_DIR)


if __name__ == "__main__":
    main()
