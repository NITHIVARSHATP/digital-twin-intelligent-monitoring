from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "FAIR_model_preparation" / "FAIR_exploratory_model_dataset_PASS_only.csv"
OUT = ROOT / "rerun_outputs"
OUT.mkdir(exist_ok=True)

FEATURES = [
    "vibration_rms", "vibration_crest_factor", "vibration_peak_abs",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_26000_hz",
]
df = pd.read_csv(INPUT).dropna(subset=FEATURES).copy()
baseline = df[df["phase"] == "01-Start 3V"].copy()
recordings = (baseline[["global_seq_idx", "recording"]].drop_duplicates()
              .sort_values("global_seq_idx"))
cut = int(len(recordings) * 0.75)
train_ids = set(recordings.iloc[:cut]["recording"])
valid_ids = set(recordings.iloc[cut:]["recording"])
train = baseline[baseline.recording.isin(train_ids)]

model = Pipeline([
    ("scaler", RobustScaler()),
    ("iforest", IsolationForest(
        n_estimators=300, contamination=0.05, random_state=42
    ))
])
model.fit(train[FEATURES])

df["anomaly_score"] = -model.decision_function(df[FEATURES])
df["anomaly_flag"] = model.predict(df[FEATURES]) == -1
df["evaluation_role"] = np.where(
    df.phase == "01-Start 3V",
    np.where(df.recording.isin(valid_ids), "held_out_baseline_validation", "baseline_training"),
    "operating_regime_transfer_probe"
)
df.to_csv(OUT / "FAIR_isolation_forest_window_scores.csv", index=False)

summary = (df.groupby("phase", as_index=False)
           .agg(windows=("recording", "size"),
                recordings=("recording", "nunique"),
                anomaly_rate=("anomaly_flag", "mean"),
                median_anomaly_score=("anomaly_score", "median")))
summary.to_csv(OUT / "FAIR_isolation_forest_phase_summary.csv", index=False)

print("Training baseline recordings:", len(train_ids))
print("Training windows:", len(train))
print("Held-out baseline recordings:", len(valid_ids))
print("Held-out baseline windows:", len(baseline[baseline.recording.isin(valid_ids)]))
print(summary.to_string(index=False))
print("CAUTION: anomaly scores indicate deviation from the Phase 1 baseline, not confirmed faults.")
