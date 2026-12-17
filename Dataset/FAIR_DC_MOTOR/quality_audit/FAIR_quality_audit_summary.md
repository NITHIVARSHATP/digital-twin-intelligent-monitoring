# F.A.I.R. DC Motor Dataset — Comprehensive Quality Audit Summary

## 1. Dataset Integrity & Scope
- **Recordings audited:** 377 HDF5 files (0 extraction errors in `FAIR_extraction_errors.csv`, 377/377 Excel-HDF5 mapping).
- **Windows audited:** 7540 100 ms windows (20 complete windows per recording at 51,200 Hz; 0 missing values in extracted features).
- **Recording-level status:** **PASS:** 246 | **REVIEW:** 21 | **FLAG:** 110
- **Window-level status:** **PASS:** 5292 | **REVIEW:** 102 | **FLAG:** 2146

## 2. Phase-Wise Summary

| phase | recordings_total | recordings_pass | recordings_review | recordings_flag | windows_total | windows_pass | windows_review | windows_flag | recordings_with_any_rail_hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01-Start 3V | 161 | 160 | 1 | 0 | 3220 | 3220 | 0 | 0 | 0 |
| 02-Change 5V | 90 | 49 | 13 | 28 | 1800 | 1196 | 88 | 516 | 32 |
| 03-Re_start 3V | 39 | 36 | 3 | 0 | 780 | 780 | 0 | 0 | 0 |
| 04-Change 5V | 87 | 1 | 4 | 82 | 1740 | 96 | 14 | 1630 | 85 |

## 3. Baseline vs Named Concern Recordings

| phase | recording | quality_status | quality_reasons | raw_vib_min | raw_vib_max | raw_n_rail_hits | raw_max_flat_run | win_rms_mean | raw_cur_mean | raw_vol_mean | speed_rpm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01-Start 3V | MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5 | PASS | OK | -3.4136 | 3.2856 | 0 | 1 | 0.8506 | 1.6254 | 2.9672 | 7919.3755 |
| 02-Change 5V | MOTOR-DC_2020_12_02_17_43_24_Analogico.hdf5 | FLAG | NEAR_ZERO_ELECTRICAL(raw_V=0.531,raw_I=0.002,win_cnt=20); LOW_VARIATION_DEAD_SIGNAL(win_cnt=11,min_rms=0.003); WIDESPREAD_SATURATION_CLIPPING(flag_wins=20/20,rail_pct=0.00%) | -8.4502 | 7.9912 | 0 | 3 | 0.6015 | 0.0018 | 0.5314 | 13041.0301 |
| 04-Change 5V | MOTOR-DC_2020_12_02_17_57_43_Analogico.hdf5 | FLAG | WIDESPREAD_SATURATION_CLIPPING(flag_wins=20/20,rail_pct=10.36%) | -52.2995 | 52.3005 | 10687 | 40 | 19.1059 | 2.5626 | 4.8402 | 9760.9430 |
| 04-Change 5V | MOTOR-DC_2020_12_02_18_00_35_Analogico.hdf5 | FLAG | NEAR_ZERO_ELECTRICAL(raw_V=0.068,raw_I=-0.000,win_cnt=20); LOW_VARIATION_DEAD_SIGNAL(win_cnt=20,min_rms=0.003); WIDESPREAD_SATURATION_CLIPPING(flag_wins=20/20,rail_pct=0.00%) | -1.1055 | 0.1464 | 0 | 3 | 0.0345 | -0.0001 | 0.0680 | 7200.0000 |

## 4. Data-Driven Threshold Justification
- **Hardware saturation rail (`|vib| >= 52.29`):** 117 recordings hit the exact clipping ceiling (`-52.299471` / `+52.300460`); 0 non-clipping recordings exceed `|vib| >= 45`.
- **Flatline run (`max_flat_run >= 4`):** Across all 5,372 non-rail windows, maximum consecutive identical samples never exceeds 3; runs `>= 4` (up to 40) occur exclusively during rail saturation.
- **Near-zero electrical (`raw_V < 1.0` or `raw_I < 0.1`):** Isolates shutdown/coast-down records (`17_43_24`, `18_00_35`), while `raw_I < 0.5` isolates the `17_43_20` current-drop transient.
- **Low signal variation (`vibration_rms < 0.3`):** Baseline `01-Start 3V` 1st percentile is `0.858`; `< 0.30` isolates stopped/coast-down windows in `17_43_24` and `18_00_35`.

## 5. Suitability & Calibration Recommendations
- **Reliable measurements:** `01-Start 3V` and `03-Re_start 3V` provide unclipped vibration and raw electrical waveforms.
- **Measurements needing calibration or review/exclusion:** High-amplitude vibration in `02-Change 5V` (32 recordings hit rail) and `04-Change 5V` (85/87 recordings hit rail) is truncated at `~±52.3` uncalibrated units; Excel `Voltage`/`Current` snapshot columns disagree with raw HDF5 averages in 25+ recordings and should not override raw HDF5 electrical channels.
- **Next-stage suitability:** Suitable for exploratory anomaly/degradation-index development **if** (a) `FLAG` shutdown/saturated windows are separated from unclipped windows, (b) raw HDF5 electrical channels are used instead of mismatched Excel snapshots, and (c) uncalibrated vibration units are normalized rather than compared against physical ISO 10816 thresholds.