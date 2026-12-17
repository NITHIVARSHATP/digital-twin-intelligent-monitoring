"""
Standalone Reproducible Data-Quality Audit for the F.A.I.R. Brushed DC Motor Dataset.

Reads:
  - Dataset/FAIR_DC_MOTOR/full_dataset_features/FAIR_all_recordings_window_features.csv
  - Dataset/FAIR_DC_MOTOR/full_dataset_features/FAIR_recording_inventory.csv
  - Dataset/FAIR_DC_MOTOR/full_dataset_features/FAIR_excel_hdf5_mapping_audit.csv
  - Dataset/FAIR_DC_MOTOR/full_dataset_features/FAIR_extraction_errors.csv
  - Dataset/FAIR_DC_MOTOR/open_DC_motor-processing data.xlsx
  - Original HDF5 recordings in the four experiment phase folders (read-only)

Writes all audit outputs into Dataset/FAIR_DC_MOTOR/quality_audit/.
Does not modify any original dataset files, models, training code, or dashboard files.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Paths ────────────────────────────────────────────────────────
AUDIT_DIR = Path(__file__).resolve().parent
DATA_ROOT = AUDIT_DIR.parent
FEAT_DIR = DATA_ROOT / "full_dataset_features"
EXCEL_PATH = DATA_ROOT / "open_DC_motor-processing data.xlsx"

PHASES = ["01-Start 3V", "02-Change 5V", "03-Re_start 3V", "04-Change 5V"]

# ── Empirically Justified Thresholds ─────────────────────────────
# Hardware ADC/DAQ rail observed across 117 clipped recordings: [-52.299471, +52.300460]
RAIL_ABS_THRESHOLD = 52.29
# Max consecutive identical samples in non-rail windows (n=5,372) is 3; >=4 only occurs at rail saturation
FLATLINE_RUN_FLAG = 4
# >=5 rail-clipped samples in a 5,120-sample (100 ms) window materially distorts peak/RMS/PSD
WINDOW_RAIL_FLAG_SAMPLES = 5
# Near-zero electrical thresholds (nominal 3V/5V regimes have min 2.02V, 1.07A outside shutdowns)
LOW_VOLTAGE_FLAG = 1.0
LOW_CURRENT_FLAG = 0.10
LOW_CURRENT_REVIEW = 0.50
# Minimum RMS threshold: 01-Start 3V p01 is 0.858; <0.30 only occurs in stopped/coast-down records
LOW_RMS_FLAG = 0.30
# Crest factor > 8.0 flags impulsive spikes (01-Start 3V max=5.58, 03-Re_start 3V max=5.22)
HIGH_CREST_FACTOR_REVIEW = 8.0
# Within-recording discontinuity (max_win_rms / min_win_rms > 3.0) or Excel vs raw HDF5 mismatch
RMS_JUMP_REVIEW = 3.0
VOL_RANGE_REVIEW = 0.50
EXCEL_VOL_DIFF_REVIEW = 0.50
EXCEL_CUR_DIFF_REVIEW = 0.50
# Partial-vs-widespread clipping for recording-level FLAG vs REVIEW
REC_SEVERE_FLAG_WIN_FRAC = 0.50
REC_SEVERE_RAIL_PCT = 1.00


def max_consecutive_zero_diff(arr: np.ndarray) -> int:
    """Return longest run length of consecutive identical samples."""
    if arr.size < 2:
        return int(arr.size)
    dv = np.diff(arr)
    if not np.any(dv == 0):
        return 1
    is_zero = (dv == 0).astype(np.int32)
    padded = np.concatenate(([0], is_zero, [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int((ends - starts).max()) + 1


def inspect_hdf5_recording(hdf5_path: Path, phase: str) -> tuple[dict, list[dict]]:
    """Read raw HDF5 channels (read-only) and compute recording + window raw metrics."""
    with h5py.File(hdf5_path, "r") as h5:
        ds = h5["open_DC_motor"]
        arr = ds[...]
        fs = float(ds.attrs.get("Frequency per channel", 51200.0))
        vib = arr[:, 0].astype(np.float64)
        cur = arr[:, 1].astype(np.float64)
        vol = arr[:, 2].astype(np.float64)

    n_samples = len(vib)
    nonfinite_vib = int(np.sum(~np.isfinite(vib)))
    nonfinite_cur = int(np.sum(~np.isfinite(cur)))
    nonfinite_vol = int(np.sum(~np.isfinite(vol)))

    vmax = float(np.max(vib))
    vmin = float(np.min(vib))
    n_at_max = int(np.sum(vib == vmax))
    n_at_min = int(np.sum(vib == vmin))
    n_rail_pos = int(np.sum(vib >= RAIL_ABS_THRESHOLD))
    n_rail_neg = int(np.sum(vib <= -RAIL_ABS_THRESHOLD))
    n_rail_total = n_rail_pos + n_rail_neg
    pct_rail = 100.0 * n_rail_total / n_samples

    rec_max_flat_run = max_consecutive_zero_diff(vib)
    pct_zero_diff = 100.0 * float(np.sum(np.diff(vib) == 0)) / max(1, n_samples - 1)

    spw = int(round(0.10 * fs))
    n_win = n_samples // spw
    win_records = []
    win_rms_vals = []
    win_vol_vals = []

    for wi in range(n_win):
        s, e = wi * spw, (wi + 1) * spw
        sv = vib[s:e]
        sc = cur[s:e]
        su = vol[s:e]

        w_nonfinite = int(np.sum(~np.isfinite(sv)) + np.sum(~np.isfinite(sc)) + np.sum(~np.isfinite(su)))
        w_rail = int(np.sum(np.abs(sv) >= RAIL_ABS_THRESHOLD))
        w_mfr = max_consecutive_zero_diff(sv)
        w_zero_diff_pct = 100.0 * float(np.sum(np.diff(sv) == 0)) / max(1, len(sv) - 1)
        w_rms = float(np.sqrt(np.mean((sv - np.mean(sv)) ** 2)))
        w_vol_mean = float(np.mean(su))
        w_cur_mean = float(np.mean(sc))

        win_rms_vals.append(w_rms)
        win_vol_vals.append(w_vol_mean)
        win_records.append({
            "phase": phase,
            "recording": hdf5_path.name,
            "window_index": wi,
            "raw_nonfinite": w_nonfinite,
            "raw_rail_hits": w_rail,
            "raw_rail_pct": 100.0 * w_rail / len(sv),
            "raw_max_flat_run": w_mfr,
            "raw_zero_diff_pct": w_zero_diff_pct,
            "raw_vib_min": float(np.min(sv)),
            "raw_vib_max": float(np.max(sv)),
            "raw_cur_mean": w_cur_mean,
            "raw_cur_std": float(np.std(sc)),
            "raw_vol_mean": w_vol_mean,
            "raw_vol_std": float(np.std(su)),
        })

    win_rms_arr = np.asarray(win_rms_vals, dtype=np.float64)
    win_vol_arr = np.asarray(win_vol_vals, dtype=np.float64)

    rec_meta = {
        "phase": phase,
        "recording": hdf5_path.name,
        "raw_samples": n_samples,
        "raw_fs_hz": fs,
        "raw_nonfinite_total": nonfinite_vib + nonfinite_cur + nonfinite_vol,
        "raw_vib_min": vmin,
        "raw_vib_max": vmax,
        "raw_vib_mean": float(np.mean(vib)),
        "raw_vib_std": float(np.std(vib)),
        "raw_n_at_min": n_at_min,
        "raw_n_at_max": n_at_max,
        "raw_n_rail_hits": n_rail_total,
        "raw_pct_rail_hits": pct_rail,
        "raw_max_flat_run": rec_max_flat_run,
        "raw_zero_diff_pct": pct_zero_diff,
        "raw_cur_mean": float(np.mean(cur)),
        "raw_cur_std": float(np.std(cur)),
        "raw_vol_mean": float(np.mean(vol)),
        "raw_vol_std": float(np.std(vol)),
        "win_rms_jump_ratio": float(win_rms_arr.max() / max(1e-9, win_rms_arr.min())),
        "win_rms_cv": float(win_rms_arr.std() / max(1e-9, win_rms_arr.mean())),
        "win_vol_range": float(win_vol_arr.max() - win_vol_arr.min()),
    }
    return rec_meta, win_records


def classify_window(row: pd.Series) -> tuple[str, list[str]]:
    """Assign PASS / REVIEW / FLAG and reason codes to a single 100 ms window."""
    flag_reasons = []
    review_reasons = []

    if row["raw_nonfinite"] > 0 or pd.isna(row["vibration_rms"]) or pd.isna(row["vibration_crest_factor"]):
        flag_reasons.append("NON_FINITE_OR_MISSING_FEATURE")
    if row["raw_rail_hits"] >= WINDOW_RAIL_FLAG_SAMPLES or row["raw_max_flat_run"] >= FLATLINE_RUN_FLAG:
        flag_reasons.append(f"SATURATION_CLIPPING_SEVERE(rail_hits={int(row['raw_rail_hits'])},flat_run={int(row['raw_max_flat_run'])})")
    if row["raw_vol_mean"] < LOW_VOLTAGE_FLAG or row["raw_cur_mean"] < LOW_CURRENT_FLAG:
        flag_reasons.append(f"NEAR_ZERO_ELECTRICAL(V={row['raw_vol_mean']:.3f},I={row['raw_cur_mean']:.3f})")
    if row["vibration_rms"] < LOW_RMS_FLAG:
        flag_reasons.append(f"LOW_VARIATION_DEAD_SIGNAL(rms={row['vibration_rms']:.3f})")

    if flag_reasons:
        return "FLAG", flag_reasons

    if 1 <= row["raw_rail_hits"] < WINDOW_RAIL_FLAG_SAMPLES:
        review_reasons.append(f"SATURATION_TOUCH_MINOR(rail_hits={int(row['raw_rail_hits'])})")
    if LOW_CURRENT_FLAG <= row["raw_cur_mean"] < LOW_CURRENT_REVIEW:
        review_reasons.append(f"REDUCED_CURRENT_TRANSIENT(I={row['raw_cur_mean']:.3f})")
    if row["vibration_crest_factor"] > HIGH_CREST_FACTOR_REVIEW:
        review_reasons.append(f"HIGH_CREST_FACTOR_SPIKE(cf={row['vibration_crest_factor']:.2f})")

    if review_reasons:
        return "REVIEW", review_reasons

    return "PASS", ["OK"]


def classify_recording(row: pd.Series) -> tuple[str, list[str]]:
    """Assign PASS / REVIEW / FLAG and reason codes to a recording."""
    flag_reasons = []
    review_reasons = []

    if row["raw_nonfinite_total"] > 0 or row["feature_missing_count"] > 0:
        flag_reasons.append("MISSING_OR_NONFINITE_VALUES")
    if row["raw_vol_mean"] < LOW_VOLTAGE_FLAG or row["raw_cur_mean"] < LOW_CURRENT_FLAG or row["n_win_near_zero_elec"] > 0:
        flag_reasons.append(f"NEAR_ZERO_ELECTRICAL(raw_V={row['raw_vol_mean']:.3f},raw_I={row['raw_cur_mean']:.3f},win_cnt={int(row['n_win_near_zero_elec'])})")
    if row["n_win_low_rms"] > 0:
        flag_reasons.append(f"LOW_VARIATION_DEAD_SIGNAL(win_cnt={int(row['n_win_low_rms'])},min_rms={row['win_rms_min']:.3f})")
    if row["win_flag_frac"] >= REC_SEVERE_FLAG_WIN_FRAC or row["raw_pct_rail_hits"] >= REC_SEVERE_RAIL_PCT:
        flag_reasons.append(f"WIDESPREAD_SATURATION_CLIPPING(flag_wins={int(row['win_flag_count'])}/{int(row['complete_100ms_windows'])},rail_pct={row['raw_pct_rail_hits']:.2f}%)")

    if flag_reasons:
        return "FLAG", flag_reasons

    if row["win_flag_count"] > 0 or row["raw_n_rail_hits"] > 0:
        review_reasons.append(f"PARTIAL_SATURATION_CLIPPING(flag_wins={int(row['win_flag_count'])},review_wins={int(row['win_review_count'])},rail_hits={int(row['raw_n_rail_hits'])})")
    if row["n_win_reduced_cur"] > 0:
        review_reasons.append(f"REDUCED_CURRENT_TRANSIENT(raw_I={row['raw_cur_mean']:.3f})")
    if row["win_rms_jump_ratio"] > RMS_JUMP_REVIEW or row["win_vol_range"] > VOL_RANGE_REVIEW:
        review_reasons.append(f"WITHIN_RECORDING_DISCONTINUITY(rms_jump={row['win_rms_jump_ratio']:.2f},vol_range={row['win_vol_range']:.3f})")
    if row["excel_raw_vol_diff"] > EXCEL_VOL_DIFF_REVIEW or row["excel_raw_cur_diff"] > EXCEL_CUR_DIFF_REVIEW:
        review_reasons.append(f"EXCEL_HDF5_METADATA_DISCREPANCY(dV={row['excel_raw_vol_diff']:.2f},dI={row['excel_raw_cur_diff']:.2f})")
    if row["win_cf_max"] > HIGH_CREST_FACTOR_REVIEW:
        review_reasons.append(f"EXTREME_CREST_FACTOR_SPIKE(max_cf={row['win_cf_max']:.2f})")

    if review_reasons:
        return "REVIEW", review_reasons

    return "PASS", ["OK"]


def generate_plots(rec_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    """Create audit plots in AUDIT_DIR."""
    sns.set_theme(style="whitegrid", context="notebook")
    status_palette = {"PASS": "#10B981", "REVIEW": "#F59E0B", "FLAG": "#EF4444"}
    phase_palette = {
        "01-Start 3V": "#1f77b4",
        "02-Change 5V": "#ff7f0e",
        "03-Re_start 3V": "#2ca02c",
        "04-Change 5V": "#d62728",
    }

    # 1. Vibration RMS Distribution across Phases & Quality Status
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ph in PHASES:
        sub = win_df[win_df["phase"] == ph]
        sns.kdeplot(sub["vibration_rms"], ax=axes[0], label=ph, color=phase_palette[ph], fill=True, alpha=0.2)
    axes[0].axvline(LOW_RMS_FLAG, color="black", linestyle="--", linewidth=1, label=f"Low-RMS Flag ({LOW_RMS_FLAG})")
    axes[0].set_title("Window Vibration RMS Distribution by Phase (n=7,540)")
    axes[0].set_xlabel("Vibration RMS (raw uncalibrated units)")
    axes[0].legend(fontsize=8)

    sns.boxplot(data=win_df, x="phase", y="vibration_rms", hue="quality_status", palette=status_palette, ax=axes[1])
    axes[1].set_title("Window Vibration RMS by Phase & Audit Status")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "01_vibration_rms_distribution.png", dpi=150)
    plt.close()

    # 2. Phase-Wise Quality Comparison (Recordings & Windows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rec_ct = pd.crosstab(rec_df["phase"], rec_df["quality_status"]).reindex(index=PHASES, columns=["PASS", "REVIEW", "FLAG"], fill_value=0)
    rec_ct.plot(kind="bar", stacked=True, color=[status_palette[c] for c in rec_ct.columns], ax=axes[0])
    axes[0].set_title("Recording-Level Quality Status by Phase (n=377)")
    axes[0].set_ylabel("Number of Recordings")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    win_ct = pd.crosstab(win_df["phase"], win_df["quality_status"]).reindex(index=PHASES, columns=["PASS", "REVIEW", "FLAG"], fill_value=0)
    win_ct.plot(kind="bar", stacked=True, color=[status_palette[c] for c in win_ct.columns], ax=axes[1])
    axes[1].set_title("Window-Level Quality Status by Phase (n=7,540)")
    axes[1].set_ylabel("Number of 100 ms Windows")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "02_phase_wise_quality_comparison.png", dpi=150)
    plt.close()

    # 3. Saturation Indicators
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for st in ["PASS", "REVIEW", "FLAG"]:
        sub = rec_df[rec_df["quality_status"] == st]
        axes[0].scatter(sub["win_rms_mean"], sub["raw_pct_rail_hits"], label=st, color=status_palette[st], alpha=0.8, s=35)
    axes[0].axhline(REC_SEVERE_RAIL_PCT, color="black", linestyle="--", linewidth=1, label=f"Severe Rail % ({REC_SEVERE_RAIL_PCT}%)")
    axes[0].set_xlabel("Recording Mean Vibration RMS")
    axes[0].set_ylabel("% Samples at Hardware Rail (|vib| >= 52.29)")
    axes[0].set_title("Saturation Rail-Hit % vs Vibration RMS")
    axes[0].legend(fontsize=8)

    for st in ["PASS", "REVIEW", "FLAG"]:
        sub = rec_df[rec_df["quality_status"] == st]
        axes[1].scatter(sub["raw_max_flat_run"], sub["raw_n_rail_hits"], label=st, color=status_palette[st], alpha=0.8, s=35)
    axes[1].axvline(FLATLINE_RUN_FLAG, color="black", linestyle="--", linewidth=1, label=f"Flatline Run Threshold ({FLATLINE_RUN_FLAG})")
    axes[1].set_xlabel("Max Consecutive Identical Samples (Flatline Run)")
    axes[1].set_ylabel("Total Rail-Hit Samples per Recording")
    axes[1].set_title("Flatline Run Length vs Rail-Hit Count")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "03_saturation_indicators.png", dpi=150)
    plt.close()

    # 4. Near-Zero Electrical Readings & Excel Discrepancies
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for st in ["PASS", "REVIEW", "FLAG"]:
        sub = rec_df[rec_df["quality_status"] == st]
        axes[0].scatter(sub["raw_vol_mean"], sub["raw_cur_mean"], label=st, color=status_palette[st], alpha=0.8, s=35)
    axes[0].axvline(LOW_VOLTAGE_FLAG, color="red", linestyle="--", linewidth=1, label=f"Voltage Flag ({LOW_VOLTAGE_FLAG} V)")
    axes[0].axhline(LOW_CURRENT_REVIEW, color="orange", linestyle=":", linewidth=1, label=f"Current Review ({LOW_CURRENT_REVIEW} A)")
    for _, r in rec_df[rec_df["recording"].str.contains("17_43_20|17_43_24|18_00_35")].iterrows():
        parts = r["recording"].split("_")
        axes[0].annotate("_".join(parts[4:7]),
                         (r["raw_vol_mean"], r["raw_cur_mean"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    axes[0].set_xlabel("Raw HDF5 Mean Voltage (V)")
    axes[0].set_ylabel("Raw HDF5 Mean Current (A)")
    axes[0].set_title("Raw HDF5 Electrical Operating Points")
    axes[0].legend(fontsize=8)

    axes[1].scatter(rec_df["raw_vol_mean"], rec_df["Voltage"], c=rec_df["quality_status"].map(status_palette), alpha=0.8, s=35)
    lims = [0, max(rec_df["raw_vol_mean"].max(), rec_df["Voltage"].max()) + 0.3]
    axes[1].plot(lims, lims, "k--", linewidth=1, label="1:1 Agreement")
    for _, r in rec_df[rec_df["excel_raw_vol_diff"] > EXCEL_VOL_DIFF_REVIEW].iterrows():
        short_id = "_".join(r["recording"].split("_")[4:7])
        axes[1].annotate(short_id, (r["raw_vol_mean"], r["Voltage"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[1].set_xlabel("Raw HDF5 Mean Voltage (V)")
    axes[1].set_ylabel("Excel Metadata Voltage (V)")
    axes[1].set_title("Excel vs Raw HDF5 Voltage Consistency")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "04_near_zero_electrical_readings.png", dpi=150)
    plt.close()

    # 5. Recording-Level Chronological Quality Timeline
    fig, ax = plt.subplots(figsize=(13, 5))
    for st in ["PASS", "REVIEW", "FLAG"]:
        sub = rec_df[rec_df["quality_status"] == st]
        ax.scatter(sub["global_seq_idx"], sub["win_rms_mean"], label=f"{st} (n={len(sub)})", color=status_palette[st], s=32, alpha=0.85)
    phase_bounds = rec_df.groupby("phase", observed=True)["global_seq_idx"].max().tolist()[:-1]
    for b in phase_bounds:
        ax.axvline(b + 0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Chronological Recording Index (1 to 377)")
    ax.set_ylabel("Recording Mean Vibration RMS")
    ax.set_title("Chronological Recording-Level Quality Audit Across All 4 Phases")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "05_recording_quality_status.png", dpi=150)
    plt.close()

    # 6. Baseline vs Concern Waveforms (17_25_04 vs 17_43_24, 17_57_43, 18_00_35)
    targets = [
        ("01-Start 3V", "MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5", "Baseline (17_25_04)"),
        ("02-Change 5V", "MOTOR-DC_2020_12_02_17_43_24_Analogico.hdf5", "Power Drop / Coast-Down (17_43_24)"),
        ("04-Change 5V", "MOTOR-DC_2020_12_02_17_57_43_Analogico.hdf5", "Peak Saturation (17_57_43)"),
        ("04-Change 5V", "MOTOR-DC_2020_12_02_18_00_35_Analogico.hdf5", "Zero-Power Low-Variation (18_00_35)"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for ax, (ph, fname, title) in zip(axes, targets):
        with h5py.File(DATA_ROOT / ph / fname, "r") as h5:
            ds = h5["open_DC_motor"]
            fs = float(ds.attrs.get("Frequency per channel", 51200.0))
            vib = ds[:, 0].astype(np.float64)
        t = np.arange(len(vib)) / fs
        ax.plot(t[::4], vib[::4], linewidth=0.5, color="#1f77b4")
        if np.max(np.abs(vib)) > 40:
            ax.axhline(52.3, color="red", linestyle="--", linewidth=0.8, label="Hardware Rail (~±52.3)")
            ax.axhline(-52.3, color="red", linestyle="--", linewidth=0.8)
            ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel("Vibration (raw)")
        ax.set_title(f"{title} — min={vib.min():.2f}, max={vib.max():.2f}, std={vib.std():.3f}")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(AUDIT_DIR / "06_baseline_vs_concern_waveforms.png", dpi=150)
    plt.close()


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, r in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    df_w = pd.read_csv(FEAT_DIR / "FAIR_all_recordings_window_features.csv")
    df_inv = pd.read_csv(FEAT_DIR / "FAIR_recording_inventory.csv")
    df_map = pd.read_csv(FEAT_DIR / "FAIR_excel_hdf5_mapping_audit.csv")
    df_err = pd.read_csv(FEAT_DIR / "FAIR_extraction_errors.csv")
    df_xl = pd.read_excel(EXCEL_PATH)

    rec_meta_list = []
    win_raw_list = []
    for ph in PHASES:
        for hdf5_path in sorted((DATA_ROOT / ph).glob("*.hdf5")):
            rmeta, wmeta = inspect_hdf5_recording(hdf5_path, ph)
            rec_meta_list.append(rmeta)
            win_raw_list.extend(wmeta)

    raw_rec_df = pd.DataFrame(rec_meta_list)
    raw_win_df = pd.DataFrame(win_raw_list)

    win_df = df_w.merge(raw_win_df, on=["phase", "recording", "window_index"], how="left")
    statuses, reasons = zip(*[classify_window(row) for _, row in win_df.iterrows()])
    win_df["quality_status"] = statuses
    win_df["quality_reasons"] = ["; ".join(r) for r in reasons]

    win_agg = win_df.groupby(["phase", "recording"], as_index=False).agg(
        win_rms_mean=("vibration_rms", "mean"),
        win_rms_std=("vibration_rms", "std"),
        win_rms_min=("vibration_rms", "min"),
        win_rms_max=("vibration_rms", "max"),
        win_peak_max=("vibration_peak_abs", "max"),
        win_cf_max=("vibration_crest_factor", "max"),
        win_dom_freq_median=("vibration_dominant_frequency_hz", "median"),
        feature_missing_count=("vibration_rms", lambda s: int(s.isna().sum())),
        win_pass_count=("quality_status", lambda s: int((s == "PASS").sum())),
        win_review_count=("quality_status", lambda s: int((s == "REVIEW").sum())),
        win_flag_count=("quality_status", lambda s: int((s == "FLAG").sum())),
        n_win_near_zero_elec=("quality_reasons", lambda s: int(s.str.contains("NEAR_ZERO_ELECTRICAL").sum())),
        n_win_low_rms=("quality_reasons", lambda s: int(s.str.contains("LOW_VARIATION_DEAD_SIGNAL").sum())),
        n_win_reduced_cur=("quality_reasons", lambda s: int(s.str.contains("REDUCED_CURRENT_TRANSIENT").sum())),
    )

    rec_df = (
        df_inv.merge(raw_rec_df, on=["phase", "recording"], how="left")
        .merge(win_agg, on=["phase", "recording"], how="left")
        .merge(df_xl[["File", "Date", "speed_rpm", "Current", "Voltage", "temp_mot", "temp_amb"]],
               left_on="recording", right_on="File", how="left")
    )
    rec_df["win_flag_frac"] = rec_df["win_flag_count"] / rec_df["complete_100ms_windows"]
    rec_df["excel_raw_vol_diff"] = (rec_df["Voltage"] - rec_df["raw_vol_mean"]).abs()
    rec_df["excel_raw_cur_diff"] = (rec_df["Current"] - rec_df["raw_cur_mean"]).abs()

    rec_df["Date_parsed"] = pd.to_datetime(rec_df["Date"], format="%d/%m/%Y %H:%M:%S,%f", errors="coerce")
    rec_df["phase"] = pd.Categorical(rec_df["phase"], categories=PHASES, ordered=True)
    rec_df = rec_df.sort_values(["phase", "Date_parsed", "recording"]).reset_index(drop=True)
    rec_df["global_seq_idx"] = np.arange(1, len(rec_df) + 1)

    r_statuses, r_reasons = zip(*[classify_recording(row) for _, row in rec_df.iterrows()])
    rec_df["quality_status"] = r_statuses
    rec_df["quality_reasons"] = ["; ".join(r) for r in r_reasons]

    rec_out_cols = [
        "global_seq_idx", "phase", "recording", "Date", "quality_status", "quality_reasons",
        "raw_samples", "raw_fs_hz", "duration_seconds", "complete_100ms_windows",
        "win_pass_count", "win_review_count", "win_flag_count",
        "raw_vib_min", "raw_vib_max", "raw_vib_std", "raw_n_rail_hits", "raw_pct_rail_hits", "raw_max_flat_run",
        "win_rms_mean", "win_rms_min", "win_rms_max", "win_rms_jump_ratio", "win_peak_max", "win_cf_max",
        "raw_cur_mean", "raw_vol_mean", "win_vol_range",
        "speed_rpm", "Current", "Voltage", "temp_mot", "temp_amb",
        "excel_raw_cur_diff", "excel_raw_vol_diff",
    ]
    rec_df[rec_out_cols].to_csv(AUDIT_DIR / "FAIR_recording_quality_report.csv", index=False)

    win_out_cols = [
        "phase", "recording", "window_index", "start_time_s", "end_time_s",
        "quality_status", "quality_reasons",
        "vibration_rms", "vibration_peak_abs", "vibration_crest_factor", "vibration_dominant_frequency_hz",
        "raw_vib_min", "raw_vib_max", "raw_rail_hits", "raw_rail_pct", "raw_max_flat_run",
        "raw_cur_mean", "raw_vol_mean", "speed_rpm", "Current", "Voltage", "temp_mot",
    ]
    win_df[win_out_cols].to_csv(AUDIT_DIR / "FAIR_window_quality_report.csv", index=False)

    phase_rows = []
    for ph in PHASES:
        rsub = rec_df[rec_df["phase"] == ph]
        wsub = win_df[win_df["phase"] == ph]
        phase_rows.append({
            "phase": ph,
            "recordings_total": len(rsub),
            "recordings_pass": int((rsub["quality_status"] == "PASS").sum()),
            "recordings_review": int((rsub["quality_status"] == "REVIEW").sum()),
            "recordings_flag": int((rsub["quality_status"] == "FLAG").sum()),
            "windows_total": len(wsub),
            "windows_pass": int((wsub["quality_status"] == "PASS").sum()),
            "windows_review": int((wsub["quality_status"] == "REVIEW").sum()),
            "windows_flag": int((wsub["quality_status"] == "FLAG").sum()),
            "recordings_with_any_rail_hit": int((rsub["raw_n_rail_hits"] > 0).sum()),
            "windows_with_any_rail_hit": int((wsub["raw_rail_hits"] > 0).sum()),
            "mean_vib_rms": float(wsub["vibration_rms"].mean()),
            "median_vib_rms": float(wsub["vibration_rms"].median()),
            "max_vib_rms": float(wsub["vibration_rms"].max()),
            "mean_raw_cur": float(rsub["raw_cur_mean"].mean()),
            "mean_raw_vol": float(rsub["raw_vol_mean"].mean()),
            "mean_speed_rpm": float(rsub["speed_rpm"].mean()),
            "mean_temp_mot": float(rsub["temp_mot"].mean()),
        })
    phase_summary = pd.DataFrame(phase_rows)
    phase_summary.to_csv(AUDIT_DIR / "FAIR_phase_quality_summary.csv", index=False)

    anom_df = rec_df[rec_df["quality_status"] != "PASS"][rec_out_cols].copy()
    anom_df.to_csv(AUDIT_DIR / "FAIR_quality_anomalies.csv", index=False)

    generate_plots(rec_df, win_df)

    n_rec_pass = int((rec_df["quality_status"] == "PASS").sum())
    n_rec_rev = int((rec_df["quality_status"] == "REVIEW").sum())
    n_rec_flag = int((rec_df["quality_status"] == "FLAG").sum())
    n_win_pass = int((win_df["quality_status"] == "PASS").sum())
    n_win_rev = int((win_df["quality_status"] == "REVIEW").sum())
    n_win_flag = int((win_df["quality_status"] == "FLAG").sum())

    key_recs = rec_df[rec_df["recording"].str.contains("17_25_04|17_43_24|17_57_43|18_00_35")]
    md_lines = [
        "# F.A.I.R. DC Motor Dataset — Comprehensive Quality Audit Summary",
        "",
        "## 1. Dataset Integrity & Scope",
        f"- **Recordings audited:** {len(rec_df)} HDF5 files ({len(df_err)} extraction errors in `FAIR_extraction_errors.csv`, {int(df_map.loc[df_map['check']=='HDF5 recordings found','count'].iloc[0])}/377 Excel-HDF5 mapping).",
        f"- **Windows audited:** {len(win_df)} 100 ms windows (20 complete windows per recording at 51,200 Hz; 0 missing values in extracted features).",
        f"- **Recording-level status:** **PASS:** {n_rec_pass} | **REVIEW:** {n_rec_rev} | **FLAG:** {n_rec_flag}",
        f"- **Window-level status:** **PASS:** {n_win_pass} | **REVIEW:** {n_win_rev} | **FLAG:** {n_win_flag}",
        "",
        "## 2. Phase-Wise Summary",
        "",
        df_to_markdown(phase_summary[["phase", "recordings_total", "recordings_pass", "recordings_review", "recordings_flag",
                        "windows_total", "windows_pass", "windows_review", "windows_flag", "recordings_with_any_rail_hit"]]),
        "",
        "## 3. Baseline vs Named Concern Recordings",
        "",
        df_to_markdown(key_recs[["phase", "recording", "quality_status", "quality_reasons", "raw_vib_min", "raw_vib_max",
                  "raw_n_rail_hits", "raw_max_flat_run", "win_rms_mean", "raw_cur_mean", "raw_vol_mean", "speed_rpm"]]),
        "",
        "## 4. Data-Driven Threshold Justification",
        f"- **Hardware saturation rail (`|vib| >= {RAIL_ABS_THRESHOLD}`):** 117 recordings hit the exact clipping ceiling (`-52.299471` / `+52.300460`); 0 non-clipping recordings exceed `|vib| >= 45`.",
        f"- **Flatline run (`max_flat_run >= {FLATLINE_RUN_FLAG}`):** Across all 5,372 non-rail windows, maximum consecutive identical samples never exceeds 3; runs `>= 4` (up to 40) occur exclusively during rail saturation.",
        f"- **Near-zero electrical (`raw_V < {LOW_VOLTAGE_FLAG}` or `raw_I < {LOW_CURRENT_FLAG}`):** Isolates shutdown/coast-down records (`17_43_24`, `18_00_35`), while `raw_I < {LOW_CURRENT_REVIEW}` isolates the `17_43_20` current-drop transient.",
        f"- **Low signal variation (`vibration_rms < {LOW_RMS_FLAG}`):** Baseline `01-Start 3V` 1st percentile is `0.858`; `< 0.30` isolates stopped/coast-down windows in `17_43_24` and `18_00_35`.",
        "",
        "## 5. Suitability & Calibration Recommendations",
        "- **Reliable measurements:** `01-Start 3V` and `03-Re_start 3V` provide unclipped vibration and raw electrical waveforms.",
        "- **Measurements needing calibration or review/exclusion:** High-amplitude vibration in `02-Change 5V` (32 recordings hit rail) and `04-Change 5V` (85/87 recordings hit rail) is truncated at `~±52.3` uncalibrated units; Excel `Voltage`/`Current` snapshot columns disagree with raw HDF5 averages in 25+ recordings and should not override raw HDF5 electrical channels.",
        "- **Next-stage suitability:** Suitable for exploratory anomaly/degradation-index development **if** (a) `FLAG` shutdown/saturated windows are separated from unclipped windows, (b) raw HDF5 electrical channels are used instead of mismatched Excel snapshots, and (c) uncalibrated vibration units are normalized rather than compared against physical ISO 10816 thresholds.",
    ]
    (AUDIT_DIR / "FAIR_quality_audit_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Audit complete: Recordings PASS={n_rec_pass}, REVIEW={n_rec_rev}, FLAG={n_rec_flag}")
    print(f"Audit complete: Windows PASS={n_win_pass}, REVIEW={n_win_rev}, FLAG={n_win_flag}")
    print("\nPhase summary:")
    print(phase_summary[["phase", "recordings_total", "recordings_pass", "recordings_review", "recordings_flag",
                         "windows_total", "windows_pass", "windows_review", "windows_flag", "recordings_with_any_rail_hit"]].to_string(index=False))
    print("\nNamed recordings:")
    print(key_recs[["phase", "recording", "quality_status", "win_pass_count", "win_review_count", "win_flag_count", "raw_n_rail_hits", "raw_max_flat_run", "win_rms_mean", "raw_cur_mean", "raw_vol_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
