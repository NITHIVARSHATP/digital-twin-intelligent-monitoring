from pathlib import Path
import pandas as pd, numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import HuberRegressor

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "FAIR_model_preparation" / "FAIR_exploratory_model_dataset_PASS_only.csv"
OUT = ROOT / "rerun_outputs"
OUT.mkdir(exist_ok=True)

VIB = ["vibration_rms","vibration_crest_factor","vibration_peak_abs",
       "vibration_band_power_0_4000_hz","vibration_band_power_4000_8000_hz",
       "vibration_band_power_8000_16000_hz","vibration_band_power_16000_26000_hz"]
COND = ["Current","Voltage","recording_speed_rpm","recording_motor_temp"]

df = pd.read_csv(INPUT).replace([np.inf,-np.inf],np.nan).dropna(subset=VIB+COND).copy()
base = df[df.phase=="01-Start 3V"].copy()
order = base[["global_seq_idx","recording"]].drop_duplicates().sort_values("global_seq_idx")
cut = int(len(order)*.75)
train_ids, valid_ids = set(order.iloc[:cut].recording), set(order.iloc[cut:].recording)
train, valid = base[base.recording.isin(train_ids)], base[base.recording.isin(valid_ids)]

# Robust feature deviation
med = train[VIB].median()
mad = (train[VIB]-med).abs().median().replace(0,np.nan)
st = ((train[VIB]-med).abs()/(1.4826*mad)).replace([np.inf,-np.inf],np.nan).max(axis=1).fillna(0)
sv = ((valid[VIB]-med).abs()/(1.4826*mad)).replace([np.inf,-np.inf],np.nan).max(axis=1).fillna(0)
st_thr = float(st.quantile(.99))

# Isolation Forest with train-calibrated 99th percentile score threshold
iso = Pipeline([("scale",RobustScaler()),("model",IsolationForest(
    n_estimators=300, contamination="auto", random_state=42))])
iso.fit(train[VIB])
it = -iso.decision_function(train[VIB])
iv = -iso.decision_function(valid[VIB])
it_thr = float(np.quantile(it,.99))

# Condition-aware RMS residual detector
reg = Pipeline([("scale",RobustScaler()),("model",HuberRegressor(max_iter=1000,epsilon=1.35))])
reg.fit(train[COND],train.vibration_rms)
rt = np.abs(train.vibration_rms.to_numpy()-reg.predict(train[COND]))
rv = np.abs(valid.vibration_rms.to_numpy()-reg.predict(valid[COND]))
rt_thr = float(np.quantile(rt,.99))

print("Training baseline recordings/windows:",len(train_ids),len(train))
print("Held-out baseline recordings/windows:",len(valid_ids),len(valid))
print("Training-calibrated thresholds:",st_thr,it_thr,rt_thr)
print("Held-out flag rates:")
print("Statistical:",float((sv>st_thr).mean()))
print("Isolation Forest:",float((iv>it_thr).mean()))
print("Condition-aware:",float((rv>rt_thr).mean()))
