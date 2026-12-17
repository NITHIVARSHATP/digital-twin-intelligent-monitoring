
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "anomaly_detection"
    / "experiment_02"
    / "outputs"
    / "experiment_02_predictions.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD PREDICTION SCORES
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required = [
    "dataset",
    "phase",
    "recording",
    "normality_score",
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

reference = df[
    df["dataset"] == "reference_validation"
].copy()

if reference.empty:
    raise ValueError("Reference validation data not found.")

print("Total evaluated windows:", len(df))
print("Reference validation windows:", len(reference))

# --------------------------------------------------
# 3. CALCULATE DIFFERENT THRESHOLDS
# --------------------------------------------------

percentiles = [1, 5, 10]

thresholds = {
    p: np.percentile(reference["normality_score"], p)
    for p in percentiles
}

print("\nCALIBRATED THRESHOLDS")

for percentile, threshold in thresholds.items():
    print(
        f"{percentile}th percentile: "
        f"{threshold:.6f}"
    )

# --------------------------------------------------
# 4. EVALUATE EACH THRESHOLD
# --------------------------------------------------

all_results = []

for percentile, threshold in thresholds.items():

    temp = df.copy()

    temp["calibration_percentile"] = percentile
    temp["threshold"] = threshold

    temp["prediction"] = np.where(
        temp["normality_score"] < threshold,
        -1,
        1,
    )

    temp["status"] = np.where(
        temp["prediction"] == -1,
        "Anomalous",
        "Reference-like",
    )

    all_results.append(temp)

results = pd.concat(
    all_results,
    ignore_index=True,
)

# --------------------------------------------------
# 5. PHASE-WISE COMPARISON
# --------------------------------------------------

summary = (
    results
    .groupby(
        ["calibration_percentile", "dataset", "phase"]
    )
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

# --------------------------------------------------
# 6. SAVE OUTPUTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_DIR / "threshold_sensitivity_predictions.csv",
    index=False,
)

summary.to_csv(
    OUTPUT_DIR / "threshold_sensitivity_summary.csv",
    index=False,
)

threshold_report = pd.DataFrame([
    {
        "percentile": p,
        "threshold": value,
    }
    for p, value in thresholds.items()
])

threshold_report.to_csv(
    OUTPUT_DIR / "threshold_values.csv",
    index=False,
)

print("\nTHRESHOLD SENSITIVITY SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nSaved outputs to:")
print(OUTPUT_DIR)

