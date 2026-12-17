# First AI Experiment: Phase-1 Baseline Isolation Forest

## Objective
Test whether an unsupervised detector can identify windows that differ from the reliable Phase-1 3V baseline.

## Data and split
- Input: 5,292 PASS windows.
- Baseline: Phase 1 (01-Start 3V) only.
- Baseline recordings: 161.
- Training recordings: 120 (2,400 windows).
- Held-out complete baseline recordings: 41 (820 windows).
- Other phases are used only as operating-regime transfer probes, not fault-labelled test data.
- Split is by recording, preventing windows from the same recording appearing in both training and held-out baseline validation.

## Features
vibration_rms, vibration_crest_factor, vibration_peak_abs, vibration_band_power_0_4000_hz, vibration_band_power_4000_8000_hz, vibration_band_power_8000_16000_hz, vibration_band_power_16000_26000_hz

## Model
RobustScaler + IsolationForest (300 trees, contamination=0.05, random_state=42).
The 5% contamination is a provisional detector setting, not an estimate of actual fault prevalence.

## Held-out baseline result
- Anomaly rate: 0.926

## Phase-wise scores
| phase          |   windows |   recordings |   anomaly_rate |   median_anomaly_score |   p95_anomaly_score | interpretation                                                                |
|:---------------|----------:|-------------:|---------------:|-----------------------:|--------------------:|:------------------------------------------------------------------------------|
| 01-Start 3V    |      3220 |          161 |         0.2730 |                -0.0731 |              0.1264 | Training baseline; in-sample score, not an unbiased performance estimate.     |
| 02-Change 5V   |      1196 |           66 |         1.0000 |                 0.1792 |              0.2083 | Different operating regime / history; anomaly response is not proof of fault. |
| 03-Re_start 3V |       780 |           39 |         1.0000 |                 0.1882 |              0.1991 | Different operating regime / history; anomaly response is not proof of fault. |
| 04-Change 5V   |        96 |            9 |         1.0000 |                 0.1744 |              0.2091 | Different operating regime / history; anomaly response is not proof of fault. |

## Interpretation cautions
- The detector is trained only on Phase 1 (3V) baseline behaviour.
- A high anomaly score in a 5V phase may reflect a changed operating regime, not deterioration or a fault.
- Phase 4 has only 9 PASS recordings, so its results are highly selected and weak for generalisation.
- This experiment is a baseline feasibility test, not a validated failure predictor.
- No fault labels or remaining-useful-life targets are available.
- Next compare against simple robust statistical limits and evaluate sensitivity to features and the provisional contamination parameter.
