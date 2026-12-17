
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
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
# 3. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

for name, df in [("Training", train_df), ("Testing", test_df)]:
    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(f"{name} data missing columns: {missing}")

    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError(f"{name} data contains invalid values.")

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# --------------------------------------------------
# 4. REFERENCE TRAIN / VALIDATION SPLIT
# --------------------------------------------------

reference_df = train_df[
    train_df["phase"] == REFERENCE_PHASE
].copy()

recordings = reference_df["recording"].unique()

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

print("\nREFERENCE SPLIT")
print("Training recordings:", len(train_recordings))
print("Validation recordings:", len(validation_recordings))


# --------------------------------------------------
# 5. SCALE FEATURES
# --------------------------------------------------

scaler = StandardScaler()

X_reference_train = scaler.fit_transform(
    reference_train[FEATURES]
)

X_reference_validation = scaler.transform(
    reference_validation[FEATURES]
)

X_other_phases = scaler.transform(
    train_df.loc[
        train_df["phase"] != REFERENCE_PHASE,
        FEATURES
    ]
)

X_test = scaler.transform(test_df[FEATURES])


# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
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


# --------------------------------------------------
# 7. EVALUATION DATASETS
# --------------------------------------------------

evaluation_sets = [
    (reference_validation, X_reference_validation,
     "reference_validation"),

    (
        train_df[train_df["phase"] != REFERENCE_PHASE],
        X_other_phases,
        "other_training_phases",
    ),

    (test_df, X_test, "chronological_test"),
]

all_predictions = []
all_summaries = []
model_metadata = {}


# --------------------------------------------------
# 8. TRAIN, CALIBRATE AND EVALUATE
# --------------------------------------------------

for model_name, model in models.items():

    print(f"\nTRAINING: {model_name}")

    model.fit(X_reference_train)

    validation_scores = model.decision_function(
        X_reference_validation
    )

    threshold = np.percentile(
        validation_scores,
        CALIBRATION_PERCENTILE,
    )

    print("Calibration threshold:", round(float(threshold), 6))

    model_metadata[model_name] = {
        "threshold": float(threshold),
        "calibration_percentile": CALIBRATION_PERCENTILE,
        "features": FEATURES,
        "reference_phase": REFERENCE_PHASE,
    }

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    joblib.dump(
        model,
        OUTPUT_DIR / f"{safe_name}.joblib",
    )

    for source_df, X, dataset_name in evaluation_sets:

        scores = model.decision_function(X)

        predictions = np.where(
            scores < threshold,
            -1,
            1,
        )

        result = source_df[
            ["phase", "recording", "window_index"]
        ].copy()

        result["model"] = model_name
        result["dataset"] = dataset_name
        result["normality_score"] = scores
        result["prediction"] = predictions

        all_predictions.append(result)

        summary = (
            result.groupby("phase")
            .agg(
                total_windows=("prediction", "size"),
                anomalous_windows=(
                    "prediction",
                    lambda x: (x == -1).sum(),
                ),
                reference_like_windows=(
                    "prediction",
                    lambda x: (x == 1).sum(),
                ),
                mean_score=("normality_score", "mean"),
            )
            .reset_index()
        )

        summary["anomaly_percentage"] = (
            summary["anomalous_windows"]
            / summary["total_windows"]
            * 100
        )

        summary["model"] = model_name
        summary["dataset"] = dataset_name

        all_summaries.append(summary)

    print(f"{model_name} training completed.")


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

summary_df = pd.concat(
    all_summaries,
    ignore_index=True,
)

predictions_df.to_csv(
    OUTPUT_DIR / "model_comparison_predictions.csv",
    index=False,
)

summary_df.to_csv(
    OUTPUT_DIR / "model_comparison_summary.csv",
    index=False,
)

joblib.dump(
    {
        "models": model_metadata,
        "scaler": scaler,
        "features": FEATURES,
        "random_state": RANDOM_STATE,
    },
    OUTPUT_DIR / "model_comparison_metadata.joblib",
)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\nMODEL COMPARISON SUMMARY")

print(
    summary_df[
        [
            "model",
            "dataset",
            "phase",
            "total_windows",
            "anomalous_windows",
            "anomaly_percentage",
        ]
    ].round(3).to_string(index=False)
)

print("\nSAVED OUTPUTS:")
print(OUTPUT_DIR)

