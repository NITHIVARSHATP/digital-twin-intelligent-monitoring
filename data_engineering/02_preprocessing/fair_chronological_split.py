"""
Create an additional chronological holdout for F.A.I.R.

This does NOT overwrite the existing random recording-group split.
It creates a second, stricter evaluation split using the latest 20% of
recordings by the source Excel Date timestamp.

Input:
  data_engineering/04_final_dataset/FAIR_preprocessed_all.csv

Outputs:
  data_engineering/04_final_dataset/FAIR_chrono_train.csv
  data_engineering/04_final_dataset/FAIR_chrono_test.csv
  data_engineering/04_final_dataset/FAIR_chrono_train_scaled.csv
  data_engineering/04_final_dataset/FAIR_chrono_test_scaled.csv
  data_engineering/04_final_dataset/FAIR_chrono_recording_split.csv
  data_engineering/04_final_dataset/FAIR_chrono_scaler.joblib
  data_engineering/03_validation_reports/FAIR_chronological_split_report.csv

The original random group split remains available for comparison.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"
REPORT_DIR = PROJECT_ROOT / "data_engineering" / "03_validation_reports"

INPUT_CSV = DATA_DIR / "FAIR_preprocessed_all.csv"

TEST_FRACTION = 0.20
DATE_FORMAT = "%d/%m/%Y %H:%M:%S,%f"

FEATURES = [
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
]

METADATA = [
    "phase",
    "recording",
    "window_index",
    "start_time_s",
    "end_time_s",
    "sampling_frequency_hz",
    "samples_in_window",
    "Date",
]


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Missing input dataset: {INPUT_CSV}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    required = FEATURES + METADATA
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse source timestamps explicitly as day/month/year.
    df["_recording_datetime"] = pd.to_datetime(
        df["Date"], format=DATE_FORMAT, errors="coerce"
    )
    if df["_recording_datetime"].isna().any():
        examples = df.loc[
            df["_recording_datetime"].isna(), "Date"
        ].head(5).tolist()
        raise ValueError(f"Could not parse Date values. Examples: {examples}")

    # Each recording must have exactly one source timestamp and one phase.
    per_recording = df.groupby("recording").agg(
        datetime_count=("_recording_datetime", "nunique"),
        phase_count=("phase", "nunique"),
        window_count=("window_index", "count"),
        first_datetime=("_recording_datetime", "first"),
        phase=("phase", "first"),
    ).reset_index()

    if (per_recording["datetime_count"] != 1).any():
        raise ValueError("A recording has multiple Date timestamps.")
    if (per_recording["phase_count"] != 1).any():
        raise ValueError("A recording appears in multiple phases.")
    if per_recording["recording"].duplicated().any():
        raise ValueError("Duplicate recording IDs found in recording summary.")

    per_recording = per_recording.sort_values(
        ["first_datetime", "recording"]
    ).reset_index(drop=True)

    n_recordings = len(per_recording)
    n_test = int(np.ceil(n_recordings * TEST_FRACTION))
    if n_test < 1 or n_test >= n_recordings:
        raise ValueError("Invalid chronological test-set size.")

    test_recordings = set(per_recording.tail(n_test)["recording"])
    train_recordings = set(per_recording.head(n_recordings - n_test)["recording"])

    if train_recordings.intersection(test_recordings):
        raise RuntimeError("Recording overlap detected.")

    train = df[df["recording"].isin(train_recordings)].copy()
    test = df[df["recording"].isin(test_recordings)].copy()

    # Confirm all windows remain assigned to one side and chronological order.
    if set(train["recording"]).intersection(set(test["recording"])):
        raise RuntimeError("Train/test recording leakage detected.")

    train = train.sort_values(["_recording_datetime", "recording", "window_index"])
    test = test.sort_values(["_recording_datetime", "recording", "window_index"])

    # Fit scaler exclusively on earlier training recordings.
    scaler = StandardScaler()
    train_scaled_values = scaler.fit_transform(train[FEATURES])
    test_scaled_values = scaler.transform(test[FEATURES])

    train_scaled = train[METADATA].copy()
    test_scaled = test[METADATA].copy()
    train_scaled[FEATURES] = train_scaled_values
    test_scaled[FEATURES] = test_scaled_values

    split = per_recording[[
        "recording", "first_datetime", "phase"
    ]].copy()
    split["split"] = np.where(
        split["recording"].isin(test_recordings), "test", "train"
    )

    # Verify strict chronology: every training timestamp precedes every test timestamp.
    latest_train = per_recording[
        per_recording["recording"].isin(train_recordings)
    ]["first_datetime"].max()
    earliest_test = per_recording[
        per_recording["recording"].isin(test_recordings)
    ]["first_datetime"].min()
    if not latest_train < earliest_test:
        raise RuntimeError(
            "Chronological boundary is not strictly increasing; inspect duplicate timestamps."
        )

    train_phase = (
        per_recording[per_recording["recording"].isin(train_recordings)]
        .groupby("phase").size().to_dict()
    )
    test_phase = (
        per_recording[per_recording["recording"].isin(test_recordings)]
        .groupby("phase").size().to_dict()
    )

    train.to_csv(DATA_DIR / "FAIR_chrono_train.csv", index=False)
    test.to_csv(DATA_DIR / "FAIR_chrono_test.csv", index=False)
    train_scaled.to_csv(DATA_DIR / "FAIR_chrono_train_scaled.csv", index=False)
    test_scaled.to_csv(DATA_DIR / "FAIR_chrono_test_scaled.csv", index=False)
    split.to_csv(DATA_DIR / "FAIR_chrono_recording_split.csv", index=False)

    joblib.dump(
        {
            "scaler": scaler,
            "feature_columns": FEATURES,
            "test_fraction": TEST_FRACTION,
            "split_method": "latest 20 percent of recordings by source Date",
            "fit_scope": "earlier training recordings only",
            "latest_train_timestamp": str(latest_train),
            "earliest_test_timestamp": str(earliest_test),
        },
        DATA_DIR / "FAIR_chrono_scaler.joblib",
    )

    report_rows = [
        ("total_recordings", n_recordings, ""),
        ("train_recordings", len(train_recordings), str(train_phase)),
        ("test_recordings", len(test_recordings), str(test_phase)),
        ("train_windows", len(train), ""),
        ("test_windows", len(test), ""),
        ("recording_overlap", len(train_recordings.intersection(test_recordings)), ""),
        ("latest_train_timestamp", str(latest_train), ""),
        ("earliest_test_timestamp", str(earliest_test), ""),
        ("strict_chronological_order", latest_train < earliest_test, ""),
        ("scaler_fit_scope", "train only", ""),
        ("existing_random_split_overwritten", False, ""),
    ]
    pd.DataFrame(
        report_rows, columns=["check", "value", "details"]
    ).to_csv(
        REPORT_DIR / "FAIR_chronological_split_report.csv", index=False
    )

    print("\n=== F.A.I.R. CHRONOLOGICAL HOLDOUT CREATED ===")
    print(f"Total recordings: {n_recordings}")
    print(f"Training recordings: {len(train_recordings)}")
    print(f"Testing recordings: {len(test_recordings)}")
    print(f"Training windows: {len(train)}")
    print(f"Testing windows: {len(test)}")
    print(f"Latest training timestamp: {latest_train}")
    print(f"Earliest testing timestamp: {earliest_test}")
    print("Recording overlap: 0")
    print(f"Training phase counts: {train_phase}")
    print(f"Testing phase counts: {test_phase}")
    print("\nThe existing random recording-group split was not overwritten.")
    print(f"Outputs saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()
