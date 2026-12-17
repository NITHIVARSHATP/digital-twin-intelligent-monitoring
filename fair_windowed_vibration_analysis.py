from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring\Dataset\FAIR_DC_MOTOR")
OUT = ROOT / "windowed_vibration_review"
FS_FALLBACK = 51200.0
WINDOW_SECONDS = 0.10

SAMPLES = {
    "01-Start 3V": "MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5",
    "02-Change 5V": "MOTOR-DC_2020_12_02_17_36_52_Analogico.hdf5",
    "03-Re_start 3V": "MOTOR-DC_2020_12_02_17_51_24_Analogico.hdf5",
    "04-Change 5V": "MOTOR-DC_2020_12_02_17_54_16_Analogico.hdf5",
}

def decode_text(value):
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    if isinstance(value, np.ndarray):
        return [decode_text(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return decode_text(value.item())
    return value

def read_vibration(path):
    with h5py.File(path, "r") as h5:
        ds = h5["open_DC_motor"]
        channels = decode_text(ds.attrs.get("Channels", []))
        if not isinstance(channels, list):
            channels = list(channels)
        if "Vibration" not in channels:
            raise ValueError(
                f"Vibration channel not identified in {path.name}. "
                f"Channels attribute: {channels}"
            )
        vib_index = channels.index("Vibration")
        try:
            fs = float(ds.attrs["Frequency per channel"])
        except Exception:
            fs = FS_FALLBACK
        x = np.asarray(ds[:, vib_index], dtype=np.float64)
    return x, fs

def calculate_window_features(x, fs, phase, recording):
    window_size = int(round(WINDOW_SECONDS * fs))
    rows = []
    band_edges = [(0, 4000), (4000, 8000), (8000, 16000), (16000, 26000)]

    for window_index, start in enumerate(range(0, len(x) - window_size + 1, window_size)):
        segment = x[start:start + window_size]
        centered = segment - np.mean(segment)
        rms = float(np.sqrt(np.mean(centered ** 2)))
        peak = float(np.max(np.abs(centered)))
        std = float(np.std(centered))
        crest = peak / rms if rms > 0 else np.nan

        # Welch PSD for each 100 ms window.
        nperseg = min(4096, len(centered))
        freqs, psd = signal.welch(
            centered, fs=fs, window="hann", nperseg=nperseg,
            noverlap=nperseg // 2, detrend="constant", scaling="density"
        )
        dominant_frequency = float(freqs[1 + np.argmax(psd[1:])]) if len(freqs) > 1 else np.nan

        row = {
            "phase": phase,
            "recording": recording,
            "window_index": window_index,
            "start_time_s": start / fs,
            "end_time_s": (start + window_size) / fs,
            "rms": rms,
            "standard_deviation": std,
            "peak_absolute": peak,
            "crest_factor": crest,
            "dominant_frequency_hz": dominant_frequency,
        }

        for low, high in band_edges:
            mask = (freqs >= low) & (freqs < high)
            if np.count_nonzero(mask) >= 2:
                power = float(np.trapezoid(psd[mask], freqs[mask]))
            else:
                power = np.nan
            row[f"band_power_{low}_{high}_hz"] = power

        rows.append(row)

    return rows

def main():
    # Create output folder before opening any files.
    OUT.mkdir(parents=True, exist_ok=True)
    if not OUT.is_dir():
        raise RuntimeError(f"Could not create output directory: {OUT}")

    all_rows = []
    for phase, filename in SAMPLES.items():
        path = ROOT / phase / filename
        if not path.is_file():
            raise FileNotFoundError(f"Representative recording not found: {path}")

        vibration, fs = read_vibration(path)
        rows = calculate_window_features(vibration, fs, phase, filename)
        all_rows.extend(rows)
        print(f"{phase}: {len(rows)} complete windows, fs={fs:.1f} Hz")

    result = pd.DataFrame(all_rows)
    csv_path = OUT / "four_phase_windowed_vibration_features.csv"
    result.to_csv(csv_path, index=False)

    # One plot showing the time evolution of RMS in each phase.
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=False)
    for ax, (phase, _) in zip(axes, SAMPLES.items()):
        part = result[result["phase"] == phase]
        ax.plot(part["start_time_s"], part["rms"], marker="o", markersize=3, linewidth=1)
        ax.set_title(phase)
        ax.set_xlabel("Time within recording (s)")
        ax.set_ylabel("Window RMS")
        ax.grid(alpha=0.25)
    fig.suptitle("Vibration RMS in consecutive 100 ms windows", y=1.01)
    fig.tight_layout()
    plot_path = OUT / "four_phase_windowed_rms.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Compact phase-level summary; these are descriptive, not fault labels.
    summary = result.groupby("phase").agg(
        windows=("rms", "count"),
        mean_window_rms=("rms", "mean"),
        median_window_rms=("rms", "median"),
        maximum_window_rms=("rms", "max"),
        mean_crest_factor=("crest_factor", "mean"),
        mean_dominant_frequency_hz=("dominant_frequency_hz", "mean"),
    ).reset_index()
    summary_path = OUT / "four_phase_windowed_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nWindowed analysis completed.")
    print(summary.to_string(index=False))
    print(f"\nOutputs saved in: {OUT}")
    print("Feature amplitudes remain in stored scale; physical calibration is not yet verified.")
    print("These phase labels describe experiment stages, not independently confirmed fault classes.")

if __name__ == "__main__":
    main()
