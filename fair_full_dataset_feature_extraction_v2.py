"""
F.A.I.R. full-dataset feature extraction — revised version.

This version preserves the original extraction outputs and writes to a new
folder named full_dataset_features_v2. It does not overwrite the old CSVs.

Important:
- vibration_rms and vibration_std are both retained for audit/comparison,
  but vibration_std is marked as redundant and excluded from model inputs.
- The final frequency band ends at the Nyquist frequency (25,600 Hz).
- Sampling-frequency fallback use is explicitly recorded.
- Raw vibration amplitudes remain in stored scale; no calibration is applied.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import signal

ROOT = Path(
    r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez"
    r"\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring"
)
DATA_ROOT = ROOT / "Dataset" / "FAIR_DC_MOTOR"
EXCEL_PATH = DATA_ROOT / "open_DC_motor-processing data.xlsx"
OUTPUT_DIR = DATA_ROOT / "full_dataset_features_v2"

WINDOW_SECONDS = 0.10
FS_FALLBACK = 51200.0
EXPECTED_FS = 51200.0
FS_TOLERANCE = 1.0

PHASE_FOLDERS = [
    "01-Start 3V",
    "02-Change 5V",
    "03-Re_start 3V",
    "04-Change 5V",
]

# These are candidate inputs for later modelling, not confirmed final inputs.
# Recording-level fields are repeated across windows and must be handled
# carefully during train/test splitting.
CANDIDATE_WINDOW_FEATURES = [
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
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
    """Read vibration samples and explicitly report sampling-frequency source."""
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

        fs_source = "hdf5_metadata"
        try:
            fs = float(ds.attrs["Frequency per channel"])
            if not np.isfinite(fs) or fs <= 0:
                raise ValueError("Sampling frequency is not finite and positive")
        except Exception as exc:
            fs = FS_FALLBACK
            fs_source = f"fallback_{FS_FALLBACK:g}_hz: {type(exc).__name__}"

        vibration = np.asarray(ds[:, vibration_index], dtype=np.float64)

    if vibration.size == 0:
        raise ValueError(f"Empty vibration channel: {hdf5_path.name}")
    if not np.isfinite(vibration).all():
        raise ValueError(f"Non-finite vibration samples found: {hdf5_path.name}")

    return vibration, fs, fs_source


def extract_recording_features(vibration, fs, phase, filename):
    samples_per_window = int(round(WINDOW_SECONDS * fs))
    if samples_per_window <= 0:
        raise ValueError("Invalid window size.")

    # Nyquist frequency is fs / 2. The last band must not exceed it.
    nyquist = fs / 2.0
    if nyquist < 25600.0 - FS_TOLERANCE:
        raise ValueError(
            f"Sampling frequency {fs:g} Hz gives Nyquist {nyquist:g} Hz, "
            "which is below the expected 25.6 kHz upper band edge."
        )

    bands = [
        (0, 4000),
        (4000, 8000),
        (8000, 16000),
        (16000, 25600),
    ]

    rows = []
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
            dominant_frequency = float(
                frequencies[1 + np.argmax(psd[1:])]
            )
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
            "vibration_std": std,  # retained for audit; redundant with RMS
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

    leftover_samples = len(vibration) - complete_windows * samples_per_window
    return rows, leftover_samples


def main():
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_ROOT}")
    if not EXCEL_PATH.is_file():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    excel = pd.read_excel(EXCEL_PATH, sheet_name="Hoja1")
    if "File" not in excel.columns:
        raise ValueError("Expected filename column 'File' was not found.")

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
            if filename in seen_files:
                errors.append({
                    "phase": phase,
                    "recording": filename,
                    "error": "Duplicate HDF5 filename encountered across phase folders",
                })
                continue
            seen_files.add(filename)

            try:
                vibration, fs, fs_source = read_vibration(hdf5_path)

                if not np.isclose(fs, EXPECTED_FS, atol=FS_TOLERANCE, rtol=0):
                    raise ValueError(
                        f"Unexpected sampling frequency {fs:g} Hz; "
                        f"expected {EXPECTED_FS:g} Hz (tolerance {FS_TOLERANCE:g} Hz)."
                    )

                features, leftover_samples = extract_recording_features(
                    vibration, fs, phase, filename
                )
                all_feature_rows.extend(features)

                recording_rows.append({
                    "phase": phase,
                    "recording": filename,
                    "samples": int(len(vibration)),
                    "sampling_frequency_hz": fs,
                    "sampling_frequency_source": fs_source,
                    "duration_seconds": len(vibration) / fs,
                    "complete_100ms_windows": len(features),
                    "leftover_samples_not_in_window_features": leftover_samples,
                    "excel_match": filename in excel_lookup.index,
                    "vibration_amplitude_units": "stored_scale_un calibrated",
                })

            except Exception as exc:
                errors.append({
                    "phase": phase,
                    "recording": filename,
                    "error": repr(exc),
                })

    feature_df = pd.DataFrame(all_feature_rows)
    recording_df = pd.DataFrame(recording_rows)

    if not feature_df.empty:
        metadata = excel.copy()
        feature_df = feature_df.merge(
            metadata,
            left_on="recording",
            right_on="File",
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        feature_df["excel_merge_status"] = feature_df["_merge"].astype(str)
        feature_df.drop(columns=["File", "_merge"], inplace=True)

    # Data-quality checks.
    duplicate_window_count = 0
    missing_feature_values = {}
    if not feature_df.empty:
        duplicate_window_count = int(
            feature_df.duplicated(
                subset=["recording", "window_index"], keep=False
            ).sum()
        )
        check_cols = [
            c for c in CANDIDATE_WINDOW_FEATURES if c in feature_df.columns
        ]
        missing_feature_values = {
            col: int(feature_df[col].isna().sum()) for col in check_cols
        }

    hdf5_names = set(seen_files)
    excel_names = set(excel["File"])
    missing_in_excel = sorted(hdf5_names - excel_names)
    missing_hdf5 = sorted(excel_names - hdf5_names)

    feature_path = OUTPUT_DIR / "FAIR_all_recordings_window_features.csv"
    recording_path = OUTPUT_DIR / "FAIR_recording_inventory.csv"
    mapping_path = OUTPUT_DIR / "FAIR_excel_hdf5_mapping_audit.csv"
    error_path = OUTPUT_DIR / "FAIR_extraction_errors.csv"
    quality_path = OUTPUT_DIR / "FAIR_feature_quality_report.csv"
    model_features_path = OUTPUT_DIR / "FAIR_candidate_model_features.txt"

    feature_df.to_csv(feature_path, index=False)
    recording_df.to_csv(recording_path, index=False)
    pd.DataFrame(errors, columns=["phase", "recording", "error"]).to_csv(
        error_path, index=False
    )

    mapping = pd.DataFrame([
        {"check": "Excel rows", "count": len(excel)},
        {"check": "Unique Excel filenames", "count": len(excel_names)},
        {"check": "HDF5 recordings found", "count": len(hdf5_names)},
        {"check": "HDF5 filenames absent from Excel", "count": len(missing_in_excel)},
        {"check": "Excel filenames absent from HDF5", "count": len(missing_hdf5)},
        {"check": "Recordings successfully extracted", "count": len(recording_df)},
        {"check": "Recordings with extraction errors", "count": len(errors)},
        {"check": "Total complete 100ms windows", "count": len(feature_df)},
        {"check": "Duplicate recording-window rows", "count": duplicate_window_count},
    ])
    mapping.to_csv(mapping_path, index=False)

    quality_rows = [
        {"check": "duplicate_recording_window_rows", "value": duplicate_window_count},
        {"check": "extraction_error_count", "value": len(errors)},
        {"check": "sampling_frequency_fallback_count",
         "value": int(recording_df["sampling_frequency_source"].str.startswith("fallback").sum())
         if not recording_df.empty else 0},
    ]
    for col, count in missing_feature_values.items():
        quality_rows.append({
            "check": f"missing_values_{col}",
            "value": count,
        })
    pd.DataFrame(quality_rows).to_csv(quality_path, index=False)

    model_features_path.write_text(
        "Candidate window-level model features (review before training):\n"
        + "\n".join(CANDIDATE_WINDOW_FEATURES)
        + "\n\nExcluded as redundant: vibration_std (equivalent to vibration_rms "
          "for the current mean-centred calculation).\n"
          "Recording-level Excel measurements are separate metadata/features; "
          "they are repeated across windows and must not be used to split rows "
          "randomly between train and test.\n",
        encoding="utf-8",
    )

    print("\n=== REVISED F.A.I.R. FEATURE EXTRACTION ===")
    print(mapping.to_string(index=False))
    print(f"\nExtraction errors: {len(errors)}")
    print(f"Duplicate recording-window rows: {duplicate_window_count}")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print("Review FAIR_extraction_errors.csv and FAIR_feature_quality_report.csv.")
    print("Vibration values remain in stored scale; no calibration was applied.")
    print("Do not randomly split individual windows for model evaluation.")


if __name__ == "__main__":
    main()
