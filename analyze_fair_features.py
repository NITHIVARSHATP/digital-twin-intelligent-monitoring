from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring\Dataset\FAIR_DC_MOTOR")
MAPPED_CSV = ROOT / "dataset_inspection_report" / "excel_with_phase_mapping.csv"
OUT = ROOT / "dataset_inspection_report" / "feature_analysis"

PHASE_ORDER = ["01-Start 3V", "02-Change 5V", "03-Re_start 3V", "04-Change 5V"]
VIB_HARMONICS = [f"{i}x[Vibration]" for i in range(1, 11)]
VIB_BANDS = [
    "0-4k_Hz[Vibration]", "4k-8k_Hz[Vibration]",
    "8k-16kHz[Vibration]", "16k-26kHz[Vibration]"
]
OPERATING = ["speed_rpm", "Current", "Voltage", "temp_mot", "temp_amb"]

def main():
    if not MAPPED_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find {MAPPED_CSV}. Run inspect_fair_dataset.py first."
        )

    df = pd.read_csv(MAPPED_CSV)
    required = ["matched_phase_folder", "Date"] + VIB_HARMONICS + VIB_BANDS + OPERATING
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["matched_phase_folder"].isin(PHASE_ORDER)].copy()
    df["matched_phase_folder"] = pd.Categorical(
        df["matched_phase_folder"], categories=PHASE_ORDER, ordered=True
    )
    df = df.sort_values("Date")
    OUT.mkdir(parents=True, exist_ok=True)

    # Export exact phase-wise descriptive statistics for key features.
    selected = OPERATING + VIB_HARMONICS + VIB_BANDS
    stats = df.groupby("matched_phase_folder", observed=False)[selected].agg(
        ["count", "mean", "std", "median", "min", "max"]
    )
    stats.to_csv(OUT / "key_feature_phase_statistics.csv")

    # Compare all ten vibration harmonics.
    harmonic_means = df.groupby("matched_phase_folder", observed=False)[VIB_HARMONICS].mean()
    ax = harmonic_means.T.plot(kind="bar", figsize=(13, 6))
    ax.set_title("Mean vibration harmonics by experimental phase")
    ax.set_xlabel("Vibration harmonic")
    ax.set_ylabel("Excel feature value (source units not independently verified)")
    ax.legend(title="Experimental phase")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "vibration_harmonics_by_phase.png", dpi=160)
    plt.close()

    # Compare four vibration frequency-band features.
    band_means = df.groupby("matched_phase_folder", observed=False)[VIB_BANDS].mean()
    ax = band_means.plot(kind="bar", figsize=(12, 6))
    ax.set_title("Mean vibration frequency-band features by phase")
    ax.set_xlabel("Experimental phase")
    ax.set_ylabel("Excel feature value (source units not independently verified)")
    ax.legend(title="Frequency band")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "vibration_bands_by_phase.png", dpi=160)
    plt.close()

    # Operating-condition trends across chronological recordings.
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for col, ax in zip(["speed_rpm", "Current", "temp_mot"], axes):
        ax.plot(df["Date"], df[col], linewidth=1)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.25)
    axes[0].set_title("Operating measurements across recording time")
    axes[-1].set_xlabel("Recording timestamp")
    fig.tight_layout()
    fig.savefig(OUT / "operating_measurements_over_time.png", dpi=160)
    plt.close(fig)

    # Return-to-3V comparison: descriptive only, not a causal wear test.
    return_comparison = df.groupby("matched_phase_folder", observed=False)[
        ["speed_rpm", "Current", "Voltage", "temp_mot"] + VIB_HARMONICS[:3] + VIB_BANDS
    ].mean()
    return_comparison.to_csv(OUT / "phase_comparison_for_review.csv")

    print("F.A.I.R. feature analysis completed.")
    print(f"Rows analysed: {len(df)}")
    print("\nRecords by phase:")
    print(df["matched_phase_folder"].value_counts(sort=False).to_string())
    print(f"\nOutputs saved to: {OUT}")
    print("Review phase_comparison_for_review.csv before interpreting the charts.")
    print("Reminder: phase differences are confounded by operating speed/voltage; do not label them as wear without further validation.")

if __name__ == "__main__":
    main()
