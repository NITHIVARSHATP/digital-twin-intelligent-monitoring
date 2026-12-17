"""
Prepare F.A.I.R. modelling datasets without changing original data.

Run from the project root:
    python prepare_fair_model_data.py

Expected inputs:
    Dataset/FAIR_DC_MOTOR/full_dataset_features/FAIR_all_recordings_window_features.csv
    Dataset/FAIR_DC_MOTOR/quality_audit/FAIR_window_quality_report.csv
    Dataset/FAIR_DC_MOTOR/quality_audit/FAIR_recording_quality_report.csv

Outputs:
    Dataset/FAIR_DC_MOTOR/model_preparation/

PASS windows form the primary exploratory dataset.
REVIEW windows are kept separately for sensitivity analysis.
FLAG windows are quarantined, not deleted.
Raw HDF5 per-window Current/Voltage means replace the Excel snapshot
columns for primary electrical inputs; Excel snapshots are retained separately.
No fault labels are invented.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Dataset" / "FAIR_DC_MOTOR"
FEATURES = DATA / "full_dataset_features" / "FAIR_all_recordings_window_features.csv"
WINDOW_AUDIT = DATA / "quality_audit" / "FAIR_window_quality_report.csv"
RECORD_AUDIT = DATA / "quality_audit" / "FAIR_recording_quality_report.csv"
OUT = DATA / "model_preparation"
OUT.mkdir(parents=True, exist_ok=True)

keys = ["phase", "recording", "window_index"]
features = pd.read_csv(FEATURES)
windows = pd.read_csv(WINDOW_AUDIT)
recordings = pd.read_csv(RECORD_AUDIT)

audit_cols = keys + [
    "quality_status", "quality_reasons", "raw_cur_mean", "raw_vol_mean",
    "raw_rail_hits", "raw_rail_pct", "raw_max_flat_run"
]
data = features.merge(windows[audit_cols], on=keys, how="left", validate="one_to_one")
if data["quality_status"].isna().any():
    raise ValueError("Unmatched windows found. Stop and investigate the audit mapping.")

data = data.rename(columns={
    "Current": "excel_current_snapshot",
    "Voltage": "excel_voltage_snapshot"
})
data["Current"] = data["raw_cur_mean"]
data["Voltage"] = data["raw_vol_mean"]

record_cols = [
    "phase", "recording", "quality_status", "quality_reasons",
    "global_seq_idx", "Date", "speed_rpm", "temp_mot", "temp_amb"
]
record_context = recordings[record_cols].rename(columns={
    "quality_status": "recording_quality_status",
    "quality_reasons": "recording_quality_reasons",
    "Date": "recording_date",
    "speed_rpm": "recording_speed_rpm",
    "temp_mot": "recording_motor_temp",
    "temp_amb": "recording_ambient_temp"
})
data = data.merge(record_context, on=["phase", "recording"], how="left", validate="many_to_one")
data["supervised_fault_label"] = pd.NA
data["label_note"] = "No independent fault ground-truth label supplied; phase is not a fault label."

data = data.sort_values(["phase", "recording", "window_index"]).reset_index(drop=True)
data.to_csv(OUT / "FAIR_all_windows_with_quality_and_raw_electrical.csv", index=False)

for status, filename in [
    ("PASS", "FAIR_exploratory_model_dataset_PASS_only.csv"),
    ("REVIEW", "FAIR_review_windows_separate.csv"),
    ("FLAG", "FAIR_flagged_windows_quarantined.csv"),
]:
    subset = data[data["quality_status"] == status].copy()
    subset.to_csv(OUT / filename, index=False)

summary = (
    data.groupby(["phase", "quality_status"], observed=False)
    .size().unstack(fill_value=0)
    .reindex(columns=["PASS", "REVIEW", "FLAG"], fill_value=0)
    .reset_index()
)
summary.to_csv(OUT / "FAIR_model_data_phase_summary.csv", index=False)

print("Preparation complete.")
print(f"All windows: {len(data)}")
print(f"PASS: {(data.quality_status == 'PASS').sum()}")
print(f"REVIEW: {(data.quality_status == 'REVIEW').sum()}")
print(f"FLAG: {(data.quality_status == 'FLAG').sum()}")
print(f"PASS recordings: {data.loc[data.quality_status == 'PASS', 'recording'].nunique()}")
print(f"Outputs: {OUT}")
