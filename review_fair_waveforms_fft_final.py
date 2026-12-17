from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring\Dataset\FAIR_DC_MOTOR")
OUT = ROOT / "dataset_inspection_report" / "raw_signal_validation" / "waveform_fft_review"
FS_FALLBACK = 51200.0

SAMPLES = {
    "01-Start 3V": "MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5",
    "02-Change 5V": "MOTOR-DC_2020_12_02_17_36_52_Analogico.hdf5",
    "03-Re_start 3V": "MOTOR-DC_2020_12_02_17_51_24_Analogico.hdf5",
    "04-Change 5V": "MOTOR-DC_2020_12_02_17_54_16_Analogico.hdf5",
}

# Read only attributes needed for this analysis. Some other HDF5 attributes
# contain malformed/non-UTF-8 text, so do not iterate over all attributes.
def safe_attr(attrs, key):
    try:
        value = attrs[key]
        if isinstance(value, bytes):
            return value.decode("latin-1", errors="replace")
        if isinstance(value, np.ndarray):
            values = value.tolist()
            if isinstance(values, list):
                return [safe_value(v) for v in values]
            return safe_value(values)
        return safe_value(value)
    except Exception as exc:
        return {"read_error": str(exc)}

def safe_value(value):
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    if isinstance(value, np.generic):
        return safe_value(value.item())
    if isinstance(value, list):
        return [safe_value(v) for v in value]
    return value

def load_vibration(path):
    with h5py.File(path, "r") as h5:
        ds = h5["open_DC_motor"]

        # Channel order was confirmed during the earlier metadata inspection.
        # Attempt to read the Channels attribute, but fall back safely if it
        # contains an encoding problem.
        channels = safe_attr(ds.attrs, "Channels")
        if not isinstance(channels, list) or "Vibration" not in channels:
            channels = ["Vibration", "Current", "Voltage"]
            channel_source = "previously verified channel order (fallback)"
        else:
            channel_source = "HDF5 Channels attribute"

        try:
            vib_idx = channels.index("Vibration")
        except (ValueError, AttributeError):
            vib_idx = 0
            channel_source = "first-column fallback; verify channel order"

        fs_value = safe_attr(ds.attrs, "Frequency per channel")
        try:
            fs = float(fs_value)
        except (TypeError, ValueError):
            fs = FS_FALLBACK

        x = np.asarray(ds[:, vib_idx], dtype=np.float64)

        # Read only the known relevant calibration metadata. Do not read
        # "channel limits": that attribute caused the UTF-8 decoding failure.
        conversion = safe_attr(ds.attrs, "Conversion constants")
        metadata_errors = {}
        for key in ("Channels", "Frequency per channel", "Conversion constants"):
            value = safe_attr(ds.attrs, key)
            if isinstance(value, dict) and "read_error" in value:
                metadata_errors[key] = value["read_error"]

    return x, fs, {
        "channels_used": channels,
        "channel_source": channel_source,
        "conversion_constants": conversion,
        "metadata_read_errors": metadata_errors,
        "channel_limits": "not read (contains malformed text encoding)"
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    fig_wave, axes_wave = plt.subplots(4, 2, figsize=(15, 13))
    fig_psd, axes_psd = plt.subplots(4, 1, figsize=(14, 13))

    for row, (phase, filename) in enumerate(SAMPLES.items()):
        path = ROOT / phase / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected representative HDF5 file not found: {path}")

        x, fs, metadata = load_vibration(path)
        t = np.arange(x.size) / fs
        x_linear = signal.detrend(x, type="linear")

        axes_wave[row, 0].plot(t, x, linewidth=0.35)
        axes_wave[row, 0].set_title(f"{phase}: full raw waveform")
        axes_wave[row, 0].set_xlabel("Time (s)")
        axes_wave[row, 0].set_ylabel("Stored amplitude")
        axes_wave[row, 0].grid(alpha=0.2)

        n_zoom = min(x.size, int(0.1 * fs))
        axes_wave[row, 1].plot(t[:n_zoom], x[:n_zoom], linewidth=0.6, label="Raw")
        axes_wave[row, 1].plot(
            t[:n_zoom], x_linear[:n_zoom], linewidth=0.6,
            alpha=0.8, label="Linear detrend"
        )
        axes_wave[row, 1].set_title(f"{phase}: first 100 ms")
        axes_wave[row, 1].set_xlabel("Time (s)")
        axes_wave[row, 1].set_ylabel("Stored amplitude")
        axes_wave[row, 1].legend()
        axes_wave[row, 1].grid(alpha=0.2)

        nperseg = min(8192, x_linear.size)
        freqs, psd = signal.welch(
            x_linear, fs=fs, window="hann", nperseg=nperseg,
            noverlap=nperseg // 2, detrend="constant", scaling="density"
        )
        axes_psd[row].semilogy(freqs[1:], psd[1:], linewidth=0.8)
        axes_psd[row].set_xlim(0, fs / 2)
        axes_psd[row].set_title(f"{phase}: Welch PSD after linear detrending")
        axes_psd[row].set_xlabel("Frequency (Hz)")
        axes_psd[row].set_ylabel("PSD (stored amplitude²/Hz)")
        axes_psd[row].grid(alpha=0.2)

        centered = x - np.mean(x)
        peak_abs = float(np.max(np.abs(centered)))
        q999 = float(np.quantile(np.abs(centered), 0.999))
        summary.append({
            "phase": phase,
            "filename": filename,
            "samples": int(x.size),
            "sampling_frequency_hz": fs,
            "duration_seconds": float(x.size / fs),
            "raw_mean": float(np.mean(x)),
            "raw_min": float(np.min(x)),
            "raw_max": float(np.max(x)),
            "raw_rms": float(np.sqrt(np.mean(x ** 2))),
            "linearly_detrended_rms": float(np.sqrt(np.mean(x_linear ** 2))),
            "centered_peak_abs": peak_abs,
            "centered_abs_99_9_percentile": q999,
            "peak_to_99_9_percentile_ratio": float(peak_abs / q999) if q999 else None,
            "channel_source": metadata["channel_source"],
            "channels_used": json.dumps(metadata["channels_used"], ensure_ascii=False),
            "conversion_constants": json.dumps(metadata["conversion_constants"], ensure_ascii=False, default=str),
            "metadata_read_errors": json.dumps(metadata["metadata_read_errors"], ensure_ascii=False),
            "channel_limits_status": metadata["channel_limits"],
        })

    fig_wave.tight_layout()
    fig_wave.savefig(OUT / "four_phase_vibration_waveforms.png", dpi=160)
    plt.close(fig_wave)

    fig_psd.tight_layout()
    fig_psd.savefig(OUT / "four_phase_vibration_welch_psd.png", dpi=160)
    plt.close(fig_psd)

    summary_df = pd.DataFrame(summary)
    # Re-create/verify the directory immediately before writing the CSV.
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "four_phase_waveform_quality_summary.csv"
    try:
        summary_df.to_csv(csv_path, index=False)
    except OSError as exc:
        # Fallback to a short, stable path under the dataset root.
        fallback_dir = ROOT / "waveform_fft_review_results"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        csv_path = fallback_dir / "four_phase_waveform_quality_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        print(f"Primary output path failed ({exc}); CSV saved to fallback: {csv_path}")

    print("Waveform and FFT review completed for the four representative recordings.")
    print(summary_df[[
        "phase", "duration_seconds", "raw_rms", "linearly_detrended_rms",
        "centered_peak_abs", "centered_abs_99_9_percentile",
        "peak_to_99_9_percentile_ratio"
    ]].to_string(index=False))
    print(f"\nOutputs saved to: {OUT}")
    print("Note: channel_limits was intentionally skipped because its text encoding is malformed.")
    print("Amplitude remains in stored scale until sensor calibration is verified.")

if __name__ == "__main__":
    main()
