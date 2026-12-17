
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"

OUTPUT_DIR = PROJECT_ROOT / "models" / "anomaly_detection" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "FAIR_chrono_train.csv"
TEST_FILE = DATA_DIR / "FAIR_chrono_test.csv"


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
# 3. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# --------------------------------------------------
# 4. SELECT PROVISIONAL REFERENCE CONDITION
# --------------------------------------------------

REFERENCE_PHASE = "01-Start 3V"

reference_df = train_df[
    train_df["phase"] == REFERENCE_PHASE
].copy()

if reference_df.empty:
    raise ValueError("Reference phase not found.")

X_reference = reference_df[FEATURES]

if not X_reference.notna().all().all():
    raise ValueError("Missing values in training features.")

print("\nReference phase:", REFERENCE_PHASE)
print("Reference windows:", len(X_reference))
print(
    "Reference recordings:",
    reference_df["recording"].nunique()
)


# --------------------------------------------------
# 5. TRAIN ISOLATION FOREST
# --------------------------------------------------

model = IsolationForest(
    n_estimators=300,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_reference)

print("\nIsolation Forest training completed.")


# --------------------------------------------------
# 6. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_dataset(df, dataset_name):

    X = df[FEATURES]

    if not X.notna().all().all():
        raise ValueError(
            f"Missing values in {dataset_name}"
        )

    predictions = model.predict(X)

    # Higher score means more normal.
    normality_scores = model.decision_function(X)

    results = df[
        ["phase", "recording", "window_index"]
    ].copy()

    results["normality_score"] = normality_scores

    results["prediction"] = predictions

    results["status"] = results["prediction"].map({
        1: "Reference-like",
        -1: "Anomalous"
    })

    results["dataset"] = dataset_name

    return results


# --------------------------------------------------
# 7. EVALUATE TRAINING AND TEST DATA
# --------------------------------------------------

train_results = evaluate_dataset(
    train_df,
    "chronological_train"
)

test_results = evaluate_dataset(
    test_df,
    "chronological_test"
)

all_results = pd.concat(
    [train_results, test_results],
    ignore_index=True
)


# --------------------------------------------------
# 8. GENERATE PHASE-WISE REPORT
# --------------------------------------------------

report = (
    all_results
    .groupby(["dataset", "phase"])
    .agg(
        total_windows=("prediction", "count"),
        reference_like=(
            "prediction",
            lambda x: (x == 1).sum()
        ),
        anomalous=(
            "prediction",
            lambda x: (x == -1).sum()
        ),
        mean_normality_score=(
            "normality_score",
            "mean"
        )
    )
    .reset_index()
)

report["anomaly_percentage"] = (
    report["anomalous"]
    / report["total_windows"]
    * 100
)

# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

joblib.dump(
    model,
    OUTPUT_DIR / "isolation_forest.joblib"
)

all_results.to_csv(
    OUTPUT_DIR / "isolation_forest_predictions.csv",
    index=False
)

report.to_csv(
    OUTPUT_DIR / "isolation_forest_phase_report.csv",
    index=False
)

print("\nPHASE-WISE ANOMALY REPORT:")
print(report.round(3).to_string(index=False))

print("\nSaved model and evaluation reports to:")
print(OUTPUT_DIR)
