from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
from scipy import signal

ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring")
DATA_ROOT = ROOT / "Dataset" / "FAIR_DC_MOTOR"
EXCEL_PATH = DATA_ROOT / "open_DC_motor-processing data.xlsx"
OUTPUT_DIR = DATA_ROOT / "full_dataset_features"
WINDOW_SECONDS = 0.10
FS_FALLBACK = 51200.0
PHASE_FOLDERS = [
    "01-Start 3V",
    "02-Change 5V",
    "03-Re_start 3V",
    "04-Change 5V",
]

def safe_decode(value):
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    if isinstance(value, np.ndarray):
        return [safe_decode(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return safe_decode(value.item())
    return value

def read_vibration(hdf5_path):
    with h5py.File(hdf5_path, "r") as h5:
        if "open_DC_motor" not in h5:
            raise KeyError(f"Dataset 'open_DC_motor' not found in {hdf5_path.name}")

        ds = h5["open_DC_motor"]
        channels = safe_decode(ds.attrs.get("Channels", []))
        if not isinstance(channels, list):
            channels = list(channels)

        if "Vibration" not in channels:
            raise ValueError(
                f"Vibration channel not identified in {hdf5_path.name}. "
                f"Channels metadata: {channels}"
            )

        vibration_index = channels.index("Vibration")
        try:
            sampling_frequency = float(ds.attrs["Frequency per channel"])
        except Exception:
            sampling_frequency = FS_FALLBACK

        vibration = np.asarray(ds[:, vibration_index], dtype=np.float64)

    if vibration.size == 0:
        raise ValueError(f"Empty vibration channel: {hdf5_path.name}")

    return vibration, sampling_frequency

def extract_recording_features(vibration, fs, phase, filename):
    samples_per_window = int(round(WINDOW_SECONDS * fs))
    if samples_per_window <= 0:
        raise ValueError("Invalid window size.")

    rows = []
    bands = [(0, 4000), (4000, 8000), (8000, 16000), (16000, 26000)]
    complete_windows = len(vibration) // samples_per_window

    for window_index in range(complete_windows):
        start = window_index * samples_per_window
        end = start + samples_per_window
        segment = vibration[start:end]
        centered = segment - np.mean(segment)

        rms = float(np.sqrt(np.mean(centered ** 2)))
        peak = float(np.max(np.abs(centered)))
        std = float(np.std(centered))
        crest_factor = peak / rms if rms > 0 else np.nan

        nperseg = min(4096, len(centered))
        frequencies, psd = signal.welch(
            centered,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )

        if len(psd) > 1:
            dominant_frequency = float(frequencies[1 + np.argmax(psd[1:])])
        else:
            dominant_frequency = np.nan

        row = {
            "phase": phase,
            "recording": filename,
            "window_index": window_index,
            "start_time_s": start / fs,
            "end_time_s": end / fs,
            "sampling_frequency_hz": fs,
            "samples_in_window": len(segment),
            "vibration_rms": rms,
            "vibration_std": std,
            "vibration_peak_abs": peak,
            "vibration_crest_factor": crest_factor,
            "vibration_dominant_frequency_hz": dominant_frequency,
        }

        for low, high in bands:
            mask = (frequencies >= low) & (frequencies < high)
            if np.count_nonzero(mask) >= 2:
                power = float(np.trapezoid(psd[mask], frequencies[mask]))
            else:
                power = np.nan
            row[f"vibration_band_power_{low}_{high}_hz"] = power

        rows.append(row)

    return rows, len(vibration) - complete_windows * samples_per_window

def main():
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_ROOT}")
    if not EXCEL_PATH.is_file():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    excel = pd.read_excel(EXCEL_PATH, sheet_name="Hoja1")
    if "File" not in excel.columns:
        raise ValueError("Expected filename column 'File' was not found in the Excel sheet.")

    excel["File"] = excel["File"].astype(str).str.strip()
    if excel["File"].duplicated().any():
        duplicates = excel.loc[excel["File"].duplicated(), "File"].tolist()
        raise ValueError(f"Duplicate filenames in Excel: {duplicates[:10]}")

    excel_lookup = excel.set_index("File", drop=False)
    all_feature_rows = []
    recording_rows = []
    seen_files = set()
    errors = []

    for phase in PHASE_FOLDERS:
        phase_dir = DATA_ROOT / phase
        if not phase_dir.is_dir():
            raise FileNotFoundError(f"Expected phase folder not found: {phase_dir}")

        files = sorted(phase_dir.glob("*.hdf5"))
        print(f"{phase}: found {len(files)} HDF5 recordings")

        for hdf5_path in files:
            filename = hdf5_path.name
            seen_files.add(filename)

            try:
                vibration, fs = read_vibration(hdf5_path)
                features, leftover_samples = extract_recording_features(
                    vibration, fs, phase, filename
                )
                all_feature_rows.extend(features)

                recording_rows.append({
                    "phase": phase,
                    "recording": filename,
                    "samples": int(len(vibration)),
                    "sampling_frequency_hz": fs,
                    "duration_seconds": len(vibration) / fs,
                    "complete_100ms_windows": len(features),
                    "leftover_samples_not_in_window_features": leftover_samples,
                    "excel_match": filename in excel_lookup.index,
                })
            except Exception as exc:
                errors.append({
                    "phase": phase,
                    "recording": filename,
                    "error": repr(exc),
                })

    feature_df = pd.DataFrame(all_feature_rows)
    recording_df = pd.DataFrame(recording_rows)

    # Merge recording-level operating measurements onto each window.
    # These are repeated per window because each window belongs to one recording.
    if not feature_df.empty:
        excel_columns = [
            col for col in excel.columns
            if col not in ("File",)
        ]
        metadata = excel[["File"] + excel_columns].copy()
        feature_df = feature_df.merge(
            metadata,
            left_on="recording",
            right_on="File",
            how="left",
            validate="many_to_one",
        )
        feature_df.drop(columns=["File"], inplace=True)

    hdf5_names = set(seen_files)
    excel_names = set(excel["File"])
    missing_in_excel = sorted(hdf5_names - excel_names)
    missing_hdf5 = sorted(excel_names - hdf5_names)

    # Save outputs even if a few recordings fail, so failures are auditable.
    feature_path = OUTPUT_DIR / "FAIR_all_recordings_window_features.csv"
    recording_path = OUTPUT_DIR / "FAIR_recording_inventory.csv"
    mapping_path = OUTPUT_DIR / "FAIR_excel_hdf5_mapping_audit.csv"
    error_path = OUTPUT_DIR / "FAIR_extraction_errors.csv"

    feature_df.to_csv(feature_path, index=False)
    recording_df.to_csv(recording_path, index=False)

    mapping = pd.DataFrame([
        {"check": "Excel rows", "count": len(excel)},
        {"check": "Unique Excel filenames", "count": len(excel_names)},
        {"check": "HDF5 recordings found", "count": len(hdf5_names)},
        {"check": "HDF5 filenames absent from Excel", "count": len(missing_in_excel)},
        {"check": "Excel filenames absent from HDF5", "count": len(missing_hdf5)},
        {"check": "Recordings successfully extracted", "count": len(recording_df)},
        {"check": "Recordings with extraction errors", "count": len(errors)},
        {"check": "Total complete 100ms windows", "count": len(feature_df)},
    ])
    mapping.to_csv(mapping_path, index=False)

    pd.DataFrame(errors, columns=["phase", "recording", "error"]).to_csv(
        error_path, index=False
    )

    print("\n=== FULL DATASET FEATURE EXTRACTION ===")
    print(mapping.to_string(index=False))
    print("\nHDF5 files absent from Excel:", missing_in_excel[:10])
    print("Excel files absent from HDF5:", missing_hdf5[:10])
    if errors:
        print("\nFirst extraction errors:")
        print(pd.DataFrame(errors).head(10).to_string(index=False))

    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print("Review mapping audit and extraction errors before using the features.")
    print("Phase names are experiment-stage descriptors, not confirmed fault labels.")
    print("Vibration remains in stored amplitude scale pending calibration verification.")
    print("Excel operating measurements are recording-level values repeated across windows.")

if __name__ == "__main__":
    main()



