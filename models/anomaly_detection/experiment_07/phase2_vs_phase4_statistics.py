
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_FILE = (
    PROJECT_ROOT
    / "data_engineering"
    / "04_final_dataset"
    / "FAIR_preprocessed_all.csv"
)

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PHASE_2 = "02-Change 5V"
PHASE_4 = "04-Change 5V"

FEATURES = [
    "vibration_rms",
    "vibration_peak_abs",
    "temp_mot",
    "Voltage",
    "Current",
    "speed_rpm",
]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

required_columns = {"phase", "recording", *FEATURES}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df[df["phase"].isin([PHASE_2, PHASE_4])].copy()

# One median value per recording.
recording_df = (
    df.groupby(["phase", "recording"], as_index=False)
    .agg({feature: "median" for feature in FEATURES})
)

phase2 = recording_df[recording_df["phase"] == PHASE_2]
phase4 = recording_df[recording_df["phase"] == PHASE_4]

if len(phase2) == 0 or len(phase4) == 0:
    raise ValueError("One or both phases contain no recordings.")


# --------------------------------------------------
# 3. HOLM MULTIPLE-TEST CORRECTION
# --------------------------------------------------

def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)

    running_max = 0.0

    for rank, index in enumerate(order):
        corrected = (n - rank) * p_values[index]
        running_max = max(running_max, corrected)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


# --------------------------------------------------
# 4. STATISTICAL COMPARISON
# --------------------------------------------------

results = []

for feature in FEATURES:

    x = phase4[feature].dropna().to_numpy()
    y = phase2[feature].dropna().to_numpy()

    if len(x) == 0 or len(y) == 0:
        raise ValueError(f"No valid values for {feature}")

    test = mannwhitneyu(
        x,
        y,
        alternative="two-sided",
        method="auto",
    )

    # Positive delta means Phase 4 tends to have higher values.
    cliff_delta = (
        2 * test.statistic / (len(x) * len(y))
    ) - 1

    results.append({
        "feature": feature,
        "phase2_recordings": len(y),
        "phase4_recordings": len(x),
        "phase2_median": np.median(y),
        "phase4_median": np.median(x),
        "median_difference_phase4_minus_phase2": (
            np.median(x) - np.median(y)
        ),
        "mann_whitney_U": test.statistic,
        "p_value": test.pvalue,
        "cliffs_delta_phase4_vs_phase2": cliff_delta,
    })


# --------------------------------------------------
# 5. CORRECT P-VALUES AND INTERPRET
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df["holm_adjusted_p_value"] = holm_adjust(
    results_df["p_value"].to_numpy()
)

results_df["significant_after_holm"] = (
    results_df["holm_adjusted_p_value"] < 0.05
)

results_df["effect_magnitude"] = results_df[
    "cliffs_delta_phase4_vs_phase2"
].abs().apply(
    lambda value:
        "negligible" if value < 0.147
        else "small" if value < 0.33
        else "medium" if value < 0.474
        else "large"
)


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

output_file = OUTPUT_DIR / "phase2_vs_phase4_statistics.csv"

results_df.to_csv(output_file, index=False)

print("\nPHASE 2 VS PHASE 4 STATISTICAL COMPARISON")
print("-" * 75)

print(
    results_df[
        [
            "feature",
            "phase2_median",
            "phase4_median",
            "p_value",
            "holm_adjusted_p_value",
            "cliffs_delta_phase4_vs_phase2",
            "significant_after_holm",
            "effect_magnitude",
        ]
    ].round(6).to_string(index=False)
)

print("\nRecording counts:")
print(f"Phase 2: {len(phase2)}")
print(f"Phase 4: {len(phase4)}")

print("\nSaved report:")
print(output_file)


