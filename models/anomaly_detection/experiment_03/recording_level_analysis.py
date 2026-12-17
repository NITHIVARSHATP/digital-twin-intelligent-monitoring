
from pathlib import Path
import pandas as pd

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
# 2. LOAD PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "dataset",
    "phase",
    "recording",
    "window_index",
    "normality_score",
    "prediction",
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("Total prediction windows:", len(df))

# --------------------------------------------------
# 3. ANALYSE EACH COMPLETE RECORDING
# --------------------------------------------------

recording_results = (
    df.groupby(["dataset", "phase", "recording"])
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
        mean_anomaly_score=("normality_score", "mean"),
        median_anomaly_score=("normality_score", "median"),
        minimum_anomaly_score=("normality_score", "min"),
        maximum_anomaly_score=("normality_score", "max"),
    )
    .reset_index()
)

recording_results["anomaly_rate_percent"] = (
    recording_results["anomalous_windows"]
    / recording_results["total_windows"]
    * 100
)

# --------------------------------------------------
# 4. PHASE-LEVEL SUMMARY
# --------------------------------------------------

phase_summary = (
    recording_results
    .groupby(["dataset", "phase"])
    .agg(
        total_recordings=("recording", "nunique"),
        total_windows=("total_windows", "sum"),
        mean_anomaly_rate=("anomaly_rate_percent", "mean"),
        mean_anomaly_score=("mean_anomaly_score", "mean"),
        fully_anomalous_recordings=(
            "anomaly_rate_percent",
            lambda x: (x == 100).sum(),
        ),
        fully_reference_like_recordings=(
            "anomaly_rate_percent",
            lambda x: (x == 0).sum(),
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

recording_results.to_csv(
    OUTPUT_DIR / "recording_level_results.csv",
    index=False,
)

phase_summary.to_csv(
    OUTPUT_DIR / "recording_level_phase_summary.csv",
    index=False,
)

print("\nRECORDING-LEVEL RESULTS")
print(recording_results.head(10).round(4).to_string(index=False))

print("\nPHASE-LEVEL SUMMARY")
print(phase_summary.round(4).to_string(index=False))

print("\nSaved results to:")
print(OUTPUT_DIR)
