
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "FAIR_chrono_train.csv"
TEST_FILE = DATA_DIR / "FAIR_chrono_test.csv"

REFERENCE_PHASE = "01-Start 3V"

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
CALIBRATION_PERCENTILE = 5


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------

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


# --------------------------------------------------
# 3. LOAD AND VALIDATE DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

for name, df in [
    ("Training", train_df),
    ("Testing", test_df),
]:
    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )

    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError(
            f"{name} dataset contains invalid feature values."
        )

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# --------------------------------------------------
# 4. SELECT REFERENCE RECORDINGS
# --------------------------------------------------

reference_df = train_df[
    train_df["phase"] == REFERENCE_PHASE
].copy()

recordings = reference_df["recording"].unique()

if len(recordings) < 2:
    raise ValueError("Not enough reference recordings.")

train_recordings, validation_recordings = train_test_split(
    recordings,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
)

reference_train = reference_df[
    reference_df["recording"].isin(train_recordings)
].copy()

reference_validation = reference_df[
    reference_df["recording"].isin(validation_recordings)
].copy()

print("\nREFERENCE DATA SPLIT")
print("Training recordings:", len(train_recordings))
print("Validation recordings:", len(validation_recordings))
print("Training windows:", len(reference_train))
print("Validation windows:", len(reference_validation))


# --------------------------------------------------
# 5. TRAIN ISOLATION FOREST
# --------------------------------------------------

model = IsolationForest(
    n_estimators=300,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(reference_train[FEATURES])

print("\nIsolation Forest training completed.")


# --------------------------------------------------
# 6. CALIBRATE THRESHOLD
# --------------------------------------------------

validation_scores = model.decision_function(
    reference_validation[FEATURES]
)

threshold = np.percentile(
    validation_scores,
    CALIBRATION_PERCENTILE,
)

print("\nTHRESHOLD CALIBRATION")
print("Calibration percentile:", CALIBRATION_PERCENTILE)
print("Anomaly threshold:", round(threshold, 6))


# --------------------------------------------------
# 7. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_dataset(df, dataset_name):

    scores = model.decision_function(df[FEATURES])

    predictions = np.where(
        scores < threshold,
        -1,
        1,
    )

    results = df[
        ["phase", "recording", "window_index"]
    ].copy()

    results["normality_score"] = scores
    results["prediction"] = predictions
    results["dataset"] = dataset_name

    results["status"] = np.where(
        predictions == -1,
        "Anomalous",
        "Reference-like",
    )

    return results


# --------------------------------------------------
# 8. EVALUATE REFERENCE VALIDATION AND OTHER DATA
# --------------------------------------------------

evaluation_sets = [
    (reference_validation, "reference_validation"),

    (
        train_df[
            train_df["phase"] != REFERENCE_PHASE
        ],
        "other_training_phases",
    ),

    (test_df, "chronological_test"),
]

results = []

for df, name in evaluation_sets:
    if not df.empty:
        results.append(evaluate_dataset(df, name))

all_results = pd.concat(
    results,
    ignore_index=True,
)


# --------------------------------------------------
# 9. PHASE-WISE REPORT
# --------------------------------------------------

report = (
    all_results
    .groupby(["dataset", "phase"])
    .agg(
        total_windows=("prediction", "size"),

        reference_like=(
            "prediction",
            lambda x: (x == 1).sum(),
        ),

        anomalous=(
            "prediction",
            lambda x: (x == -1).sum(),
        ),

        mean_normality_score=(
            "normality_score",
            "mean",
        ),
    )
    .reset_index()
)

report["anomaly_percentage"] = (
    report["anomalous"]
    / report["total_windows"]
    * 100
)


# --------------------------------------------------
# 10. SAVE MODEL AND RESULTS
# --------------------------------------------------

joblib.dump(
    model,
    OUTPUT_DIR / "isolation_forest_exp02.joblib",
)

joblib.dump(
    {
        "features": FEATURES,
        "threshold": float(threshold),
        "calibration_percentile": CALIBRATION_PERCENTILE,
        "reference_phase": REFERENCE_PHASE,
        "random_state": RANDOM_STATE,
    },
    OUTPUT_DIR / "experiment_metadata.joblib",
)

all_results.to_csv(
    OUTPUT_DIR / "experiment_02_predictions.csv",
    index=False,
)

report.to_csv(
    OUTPUT_DIR / "experiment_02_phase_report.csv",
    index=False,
)

print("\nEXPERIMENT 02 PHASE REPORT")
print(report.round(4).to_string(index=False))

print("\nSaved experiment outputs to:")
print(OUTPUT_DIR)
