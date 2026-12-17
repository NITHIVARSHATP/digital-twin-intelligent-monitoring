from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
from scipy.stats import kurtosis

ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring\Dataset\FAIR_DC_MOTOR")
PHASES = ["01-Start 3V", "02-Change 5V", "03-Re_start 3V", "04-Change 5V"]
SIGNALS = ["Vibration", "Current", "Voltage"]

def to_jsonable(value):
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    if isinstance(value, np.ndarray):
        return [to_jsonable(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, (list, tuple)):
        return [to_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)

def read_attrs_safely(obj):
    result = {}
    for key in obj.attrs.keys():
        try:
            result[str(key)] = to_jsonable(obj.attrs[key])
        except Exception as exc:
            # Keep the attribute name and error; never silently discard it.
            result[str(key)] = {"read_error": str(exc)}
    return result

def signal_features(x, fs):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"error": "No finite samples"}
    centered = x - np.mean(x)
    rms_ac = float(np.sqrt(np.mean(centered ** 2)))
    peak_abs = float(np.max(np.abs(centered)))
    rms_total = float(np.sqrt(np.mean(x ** 2)))
    crest = float(peak_abs / rms_ac) if rms_ac > 0 else None
    k = float(kurtosis(centered, fisher=False, bias=False)) if x.size > 3 and np.std(centered) > 0 else None

    # Dominant non-DC FFT component; amplitude is uncalibrated raw scale.
    window = np.hanning(x.size)
    spectrum = np.abs(np.fft.rfft(centered * window))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    if spectrum.size > 1:
        idx = int(np.argmax(spectrum[1:]) + 1)
        dominant_freq = float(freqs[idx])
        dominant_amp = float(spectrum[idx] * 2.0 / np.sum(window))
    else:
        dominant_freq, dominant_amp = None, None

    return {
        "sample_count": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "rms_total": rms_total,
        "rms_ac": rms_ac,
        "peak_abs_ac": peak_abs,
        "crest_factor": crest,
        "kurtosis_pearson": k,
        "dominant_frequency_hz": dominant_freq,
        "dominant_fft_amplitude_raw_scale": dominant_amp,
    }

def inspect_file(path, phase):
    record = {"phase": phase, "file": path.name}
    with h5py.File(path, "r") as h5:
        datasets = []
        h5.visititems(lambda name, obj: datasets.append(name) if isinstance(obj, h5py.Dataset) else None)
        record["root_attributes"] = read_attrs_safely(h5)
        record["datasets"] = {}
        for name in datasets:
            ds = h5[name]
            attrs = read_attrs_safely(ds)
            item = {"shape": list(ds.shape), "dtype": str(ds.dtype), "attributes": attrs}
            if name == "open_DC_motor" and ds.ndim == 2 and ds.shape[1] >= 3:
                data = ds[...]
                fs = attrs.get("Frequency per channel", 51200.0)
                try:
                    fs = float(fs)
                except Exception:
                    fs = 51200.0
                channels = attrs.get("Channels", SIGNALS)
                if not isinstance(channels, list) or len(channels) != data.shape[1]:
                    channels = SIGNALS[:data.shape[1]]
                item["signal_features"] = {
                    str(channels[i]): signal_features(data[:, i], fs)
                    for i in range(data.shape[1])
                }
                item["sampling_frequency_hz_used"] = fs
            record["datasets"][name] = item
    return record

def main():
    output_dir = ROOT / "dataset_inspection_report" / "raw_signal_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for phase in PHASES:
        folder = ROOT / phase
        candidates = sorted(folder.glob("*.hdf5"))
        if not candidates:
            raise FileNotFoundError(f"No HDF5 files found in {folder}")
        records.append(inspect_file(candidates[0], phase))

    report = {
        "purpose": "Validate HDF5 metadata decoding and raw-signal feature calculations on one file per phase.",
        "warning": "Signal values and FFT amplitudes remain in stored raw scale until sensor calibration and units are verified.",
        "records": records,
    }
    report_path = output_dir / "four_phase_raw_signal_validation.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for rec in records:
        for dataset_name, ds in rec["datasets"].items():
            for signal, feats in ds.get("signal_features", {}).items():
                rows.append({"phase": rec["phase"], "file": rec["file"], "signal": signal, **feats})
    csv_path = output_dir / "four_phase_raw_signal_features.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("Raw-signal validation completed for one recording per phase.")
    print(f"JSON report: {report_path}")
    print(f"Feature CSV: {csv_path}")
    print("Open the JSON report to review metadata and any individual attribute read errors.")
    print("Do not interpret raw amplitudes as physical units until calibration is confirmed.")

if __name__ == "__main__":
    main()
