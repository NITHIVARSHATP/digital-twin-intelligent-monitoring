"""
F.A.I.R. preprocessing pipeline.

Input:
  Dataset/FAIR_DC_MOTOR/full_dataset_features_v2/
      FAIR_all_recordings_window_features.csv

Outputs:
  data_engineering/04_final_dataset/
      FAIR_preprocessed_all.csv
      FAIR_train.csv
      FAIR_test.csv
      FAIR_train_scaled.csv
      FAIR_test_scaled.csv
      FAIR_recording_split.csv
      FAIR_scaler.joblib
  data_engineering/03_validation_reports/
      FAIR_preprocessing_report.csv

Important:
- Experimental phase names are NOT fault labels.
- Splitting is performed by recording, never by individual windows.
- The scaler is fitted on training recordings only.
- Vibration amplitudes remain in stored scale (not calibrated acceleration).
- Missing/non-finite candidate features cause a clear failure; no silent imputation.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


# This file is located at:
# project_root/data_engineering/02_preprocessing/fair_preprocessing.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    PROJECT_ROOT
    / "Dataset"
    / "FAIR_DC_MOTOR"
    / "full_dataset_features_v2"
    / "FAIR_all_recordings_window_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"
REPORT_DIR = PROJECT_ROOT / "data_engineering" / "03_validation_reports"

RANDOM_STATE = 42
TEST_SIZE = 0.20

PHASE_ORDER = [
    "01-Start 3V",
    "02-Change 5V",
    "03-Re_start 3V",
    "04-Change 5V",
]

WINDOW_FEATURES = [
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
]

RECORDING_FEATURES = [
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
]

MODEL_FEATURES = WINDOW_FEATURES + RECORDING_FEATURES

METADATA_COLUMNS = [
    "phase",
    "recording",
    "window_index",
    "start_time_s",
    "end_time_s",
    "sampling_frequency_hz",
    "samples_in_window",
    "Date",
]


def require_columns(df, columns):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Could not find input CSV:\n{INPUT_CSV}\n\n"
            "Check that the revised extraction script has been run and "
            "its output is in full_dataset_features_v2."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    required = METADATA_COLUMNS + MODEL_FEATURES
    require_columns(df, required)

    report = []

    def add_check(name, value, details=""):
        report.append({
            "check": name,
            "value": value,
            "details": details,
        })

    add_check("input_rows", len(df))
    add_check("input_columns", len(df.columns))
    add_check("unique_recordings", df["recording"].nunique())

    # Validate phase names. They describe experiment stages, not fault classes.
    unknown_phases = sorted(set(df["phase"].dropna()) - set(PHASE_ORDER))
    if unknown_phases:
        raise ValueError(f"Unexpected phase values: {unknown_phases}")
    if df["phase"].isna().any():
        raise ValueError("Missing phase values found.")

    # Validate identifiers and window structure.
    if df[["recording", "window_index"]].isna().any().any():
        raise ValueError("Missing recording or window_index values found.")

    duplicate_pairs = int(
        df.duplicated(subset=["recording", "window_index"]).sum()
    )
    add_check("duplicate_recording_window_pairs", duplicate_pairs)
    if duplicate_pairs:
        raise ValueError(
            f"Found {duplicate_pairs} duplicate recording/window pairs."
        )

    # Each recording must belong to exactly one phase.
    phase_counts_per_recording = df.groupby("recording")["phase"].nunique()
    if (phase_counts_per_recording != 1).any():
        raise ValueError("At least one recording is assigned to multiple phases.")

    # Validate expected window dimensions and sampling frequency.
    fs_values = sorted(df["sampling_frequency_hz"].dropna().unique().tolist())
    add_check("sampling_frequency_values_hz", json.dumps(fs_values))
    if not np.allclose(df["sampling_frequency_hz"].to_numpy(), 51200.0):
        raise ValueError("Unexpected or missing sampling frequency; expected 51200 Hz.")

    if not (df["samples_in_window"] == 5120).all():
        raise ValueError("Some windows do not contain exactly 5,120 samples.")

    duration = df["end_time_s"] - df["start_time_s"]
    if not np.allclose(duration.to_numpy(), 0.1, atol=1e-9):
        raise ValueError("Some windows do not have a 100 ms duration.")

    # Validate model feature values. Do not silently impute or drop rows.
    feature_frame = df[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    missing_counts = feature_frame.isna().sum()
    nonfinite_counts = pd.Series({
        col: int((~np.isfinite(feature_frame[col].to_numpy(dtype=float))).sum())
        for col in MODEL_FEATURES
    })

    for col in MODEL_FEATURES:
        add_check(f"missing_values__{col}", int(missing_counts[col]))
        add_check(f"nonfinite_values__{col}", int(nonfinite_counts[col]))

    if missing_counts.sum() > 0 or nonfinite_counts.sum() > 0:
        raise ValueError(
            "Missing or non-finite candidate feature values were found. "
            "Review the preprocessing report before continuing."
        )

    # RMS and population standard deviation are redundant for the current
    # mean-centred calculation. Keep RMS; do not use vibration_std as input.
    if "vibration_std" in df.columns:
        rms_std_max_diff = float(
            np.max(np.abs(
                df["vibration_rms"].to_numpy(dtype=float)
                - df["vibration_std"].to_numpy(dtype=float)
            ))
        )
        add_check("max_abs_difference_rms_vs_std", rms_std_max_diff)
    else:
        add_check("vibration_std_column_present", False)

    # Build a curated dataset with metadata + approved candidate features only.
    curated = df[METADATA_COLUMNS + MODEL_FEATURES].copy()
    curated["phase"] = pd.Categorical(
        curated["phase"], categories=PHASE_ORDER, ordered=True
    )
    curated = curated.sort_values(
        ["phase", "recording", "window_index"]
    ).reset_index(drop=True)
    curated["phase"] = curated["phase"].astype(str)

    # Assign all windows from one recording to the same split.
    groups = curated["recording"].to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(
        splitter.split(curated[MODEL_FEATURES], groups=groups)
    )

    train = curated.iloc[train_idx].copy()
    test = curated.iloc[test_idx].copy()

    train_recordings = set(train["recording"].unique())
    test_recordings = set(test["recording"].unique())
    overlap = train_recordings.intersection(test_recordings)

    if overlap:
        raise RuntimeError(
            f"Recording leakage detected between train and test: {sorted(overlap)[:5]}"
        )

    add_check("train_rows", len(train))
    add_check("test_rows", len(test))
    add_check("train_recordings", len(train_recordings))
    add_check("test_recordings", len(test_recordings))
    add_check("train_test_recording_overlap", len(overlap))

    # Fit scaling only on training data; transform test data with same scaler.
    scaler = StandardScaler()
    train_scaled_values = scaler.fit_transform(train[MODEL_FEATURES])
    test_scaled_values = scaler.transform(test[MODEL_FEATURES])

    train_scaled = train[METADATA_COLUMNS].copy()
    test_scaled = test[METADATA_COLUMNS].copy()

    train_scaled[MODEL_FEATURES] = train_scaled_values
    test_scaled[MODEL_FEATURES] = test_scaled_values

    # Store split membership at recording level for reproducibility.
    split_map = pd.DataFrame({
        "recording": sorted(train_recordings) + sorted(test_recordings),
        "split": (
            ["train"] * len(train_recordings)
            + ["test"] * len(test_recordings)
        ),
    })

    # Persist outputs.
    curated.to_csv(OUTPUT_DIR / "FAIR_preprocessed_all.csv", index=False)
    train.to_csv(OUTPUT_DIR / "FAIR_train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "FAIR_test.csv", index=False)
    train_scaled.to_csv(OUTPUT_DIR / "FAIR_train_scaled.csv", index=False)
    test_scaled.to_csv(OUTPUT_DIR / "FAIR_test_scaled.csv", index=False)
    split_map.to_csv(OUTPUT_DIR / "FAIR_recording_split.csv", index=False)

    joblib.dump(
        {
            "scaler": scaler,
            "feature_columns": MODEL_FEATURES,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "fit_scope": "training recordings only",
        },
        OUTPUT_DIR / "FAIR_scaler.joblib",
    )

    # Add feature-set and label policy to the report.
    add_check(
        "model_feature_columns",
        len(MODEL_FEATURES),
        "; ".join(MODEL_FEATURES),
    )
    add_check(
        "label_policy",
        "No supervised fault label created",
        "Phase names are experiment stages, not independently confirmed fault labels.",
    )
    add_check(
        "scaling_policy",
        "StandardScaler fitted on training set only",
    )
    add_check(
        "amplitude_unit_policy",
        "Stored amplitude scale",
        "No physical vibration calibration applied.",
    )

    pd.DataFrame(report).to_csv(
        REPORT_DIR / "FAIR_preprocessing_report.csv",
        index=False,
    )

    print("\n=== F.A.I.R. PREPROCESSING COMPLETED ===")
    print(f"Input rows: {len(df)}")
    print(f"Unique recordings: {df['recording'].nunique()}")
    print(f"Candidate model features: {len(MODEL_FEATURES)}")
    print(f"Training recordings: {len(train_recordings)}")
    print(f"Testing recordings: {len(test_recordings)}")
    print(f"Training windows: {len(train)}")
    print(f"Testing windows: {len(test)}")
    print(f"Recording overlap: {len(overlap)}")
    print(f"\nDataset outputs: {OUTPUT_DIR}")
    print(f"Validation report: {REPORT_DIR / 'FAIR_preprocessing_report.csv'}")
    print("\nReminder: phase is metadata, not a fault-class target.")


if __name__ == "__main__":
    main()
