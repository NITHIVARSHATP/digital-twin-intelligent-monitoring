
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data_engineering" / "04_final_dataset"

PREPROCESS_FILE = DATA_DIR / "FAIR_preprocessed_all.csv"
REFERENCE_TRAIN_FILE = DATA_DIR / "FAIR_chrono_train.csv"

PREDICTION_FILE = (
    PROJECT_ROOT
    / "models"
    / "anomaly_detection"
    / "experiment_05"
    / "outputs"
    / "model_comparison_predictions.csv"
)

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_PHASE = "01-Start 3V"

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

KEYS = ["phase", "recording", "window_index"]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

features_df = pd.read_csv(PREPROCESS_FILE)
reference_df = pd.read_csv(REFERENCE_TRAIN_FILE)
predictions_df = pd.read_csv(PREDICTION_FILE)

print("Feature dataset:", features_df.shape)
print("Reference training dataset:", reference_df.shape)
print("Prediction dataset:", predictions_df.shape)


# --------------------------------------------------
# 3. VALIDATE INPUTS
# --------------------------------------------------

for name, df in [
    ("Features", features_df),
    ("Reference training", reference_df),
]:
    missing = set(FEATURES + KEYS) - set(df.columns)

    if missing:
        raise ValueError(f"{name} dataset missing columns: {missing}")

missing_predictions = (
    set(KEYS + ["model", "dataset", "prediction"])
    - set(predictions_df.columns)
)

if missing_predictions:
    raise ValueError(
        f"Prediction dataset missing columns: {missing_predictions}"
    )

if features_df.duplicated(KEYS).any():
    raise ValueError("Duplicate feature keys detected.")

if not np.isfinite(features_df[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite feature values detected.")


# --------------------------------------------------
# 4. BUILD REFERENCE PROFILE
# --------------------------------------------------

reference = reference_df[
    reference_df["phase"] == REFERENCE_PHASE
].copy()

if reference.empty:
    raise ValueError("Reference phase not found in training data.")

# Reproduce the exact recording-level split used in Experiment 05.
recordings = reference["recording"].unique()

train_recordings, validation_recordings = train_test_split(
    recordings,
    test_size=0.20,
    random_state=42,
)

# Use only recordings that were used to train the anomaly models.
reference = reference[
    reference["recording"].isin(train_recordings)
].copy()

print("\nREFERENCE PROFILE")
print("Reference phase:", REFERENCE_PHASE)
print("Reference training recordings:", reference["recording"].nunique())
print("Reference training windows:", len(reference))
print("Validation recordings excluded:", len(validation_recordings))

# --------------------------------------------------
# 5. CALCULATE ROBUST REFERENCE STATISTICS
# --------------------------------------------------

profile = []

for feature in FEATURES:

    values = reference[feature].dropna().to_numpy()

    median = float(np.median(values))
    q1 = float(np.percentile(values, 25))
    q3 = float(np.percentile(values, 75))

    iqr = q3 - q1

    # Convert IQR to an approximate standard-deviation scale.
    scale = iqr / 1.349

    # Fallback when the IQR is zero.
    if scale <= 1e-12:
        scale = float(np.std(values, ddof=0))

    if scale <= 1e-12:
        scale = 1.0

    profile.append({
        "feature": feature,
        "reference_median": median,
        "reference_q1": q1,
        "reference_q3": q3,
        "reference_iqr": iqr,
        "robust_scale": scale,
    })

profile_df = pd.DataFrame(profile)

profile_df.to_csv(
    OUTPUT_DIR / "experiment_06_reference_profile.csv",
    index=False,
)


# --------------------------------------------------
# 6. MATCH ANOMALOUS PREDICTIONS WITH FEATURES
# --------------------------------------------------

anomalies = predictions_df[
    predictions_df["prediction"] == -1
].copy()

print("\nANOMALOUS PREDICTION ROWS:", len(anomalies))

matched = anomalies.merge(
    features_df[KEYS + FEATURES],
    on=KEYS,
    how="left",
    validate="many_to_one",
    indicator=True,
)

unmatched = int((matched["_merge"] != "both").sum())

print("Unmatched anomalous rows:", unmatched)

if unmatched:
    raise ValueError("Some anomaly predictions could not be matched.")

matched.drop(columns=["_merge"], inplace=True)


# --------------------------------------------------
# 7. CALCULATE FEATURE DEVIATIONS
# --------------------------------------------------

long_results = []

for row in matched.itertuples(index=False):

    row_data = row._asdict()

    for _, ref in profile_df.iterrows():

        feature = ref["feature"]
        value = float(row_data[feature])

        median = float(ref["reference_median"])
        scale = float(ref["robust_scale"])

        robust_z = (value - median) / scale

        if value > median:
            direction = "Above reference"
        elif value < median:
            direction = "Below reference"
        else:
            direction = "At reference median"

        long_results.append({
            "phase": row_data["phase"],
            "recording": row_data["recording"],
            "window_index": row_data["window_index"],
            "model": row_data["model"],
            "dataset": row_data["dataset"],
            "feature": feature,
            "observed_value": value,
            "reference_median": median,
            "robust_deviation_score": robust_z,
            "absolute_deviation_score": abs(robust_z),
            "direction": direction,
        })

explanation_df = pd.DataFrame(long_results)


# --------------------------------------------------
# 8. RANK FEATURES FOR EACH ANOMALOUS WINDOW
# --------------------------------------------------

explanation_df["feature_rank"] = (
    explanation_df
    .groupby(["model", "dataset", "recording", "window_index"])[
        "absolute_deviation_score"
    ]
    .rank(method="first", ascending=False)
)

explanation_df.to_csv(
    OUTPUT_DIR / "experiment_06_feature_deviations.csv",
    index=False,
)


# --------------------------------------------------
# 9. CREATE TOP-3 EXPLANATIONS
# --------------------------------------------------

top_features = explanation_df[
    explanation_df["feature_rank"] <= 3
].copy()

top_features.to_csv(
    OUTPUT_DIR / "experiment_06_top3_explanations.csv",
    index=False,
)


# --------------------------------------------------
# 10. FEATURE-WISE SUMMARY
# --------------------------------------------------

summary = (
    explanation_df
    .groupby(["model", "dataset", "feature"])
    .agg(
        anomalous_windows=("absolute_deviation_score", "size"),
        mean_absolute_deviation=("absolute_deviation_score", "mean"),
        median_absolute_deviation=("absolute_deviation_score", "median"),
        mean_signed_deviation=("robust_deviation_score", "mean"),
        above_reference=("direction", lambda x: (x == "Above reference").sum()),
        below_reference=("direction", lambda x: (x == "Below reference").sum()),
    )
    .reset_index()
)

summary = summary.sort_values(
    ["model", "dataset", "mean_absolute_deviation"],
    ascending=[True, True, False],
)

summary.to_csv(
    OUTPUT_DIR / "experiment_06_feature_summary.csv",
    index=False,
)


# --------------------------------------------------
# 11. PRINT RESULTS
# --------------------------------------------------

print("\nEXPERIMENT 06 SUMMARY")

print("Models:", predictions_df["model"].nunique())
print("Anomalous prediction rows:", len(anomalies))
print("Matched feature rows:", len(matched))

print("\nTOP FEATURES BY MODEL AND DATASET")

for (model_name, dataset_name), group in summary.groupby(
    ["model", "dataset"]
):

    print(f"\nMODEL: {model_name}")
    print(f"DATASET: {dataset_name}")

    print(
        group.head(5)[
            [
                "feature",
                "mean_absolute_deviation",
                "above_reference",
                "below_reference",
            ]
        ].round(4).to_string(index=False)
    )


print("\nSAVED OUTPUTS:")
print(OUTPUT_DIR)
