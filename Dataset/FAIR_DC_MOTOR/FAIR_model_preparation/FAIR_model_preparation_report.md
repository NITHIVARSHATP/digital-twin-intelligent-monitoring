# F.A.I.R. Model Data Preparation Report

## Scope
- Input feature windows: 7,540
- Matched quality-audit windows: 7,540
- PASS windows retained for primary exploratory modelling: 5,292
- REVIEW windows separated for sensitivity analysis: 102
- FLAG windows quarantined from primary modelling: 2,146
- PASS recordings represented: 275

## Phase coverage of PASS-only dataset
| phase          |   pass_windows |   pass_recordings |
|:---------------|---------------:|------------------:|
| 01-Start 3V    |           3220 |               161 |
| 02-Change 5V   |           1196 |                66 |
| 03-Re_start 3V |            780 |                39 |
| 04-Change 5V   |             96 |                 9 |

## Important modelling cautions
- This is an exploratory modelling dataset, not a final train/test split.
- No independent fault ground-truth labels are supplied; do not use phase names as fault labels.
- Keep windows from the same recording together when splitting data to avoid leakage.
- The 5V phases have substantial saturation. The PASS-only subset contains only 96 windows from Phase 4, so conclusions about late 5V behaviour will be limited.
- Current and Voltage in the prepared files are per-window raw HDF5 channel means. The Excel snapshot values are preserved separately as excel_current_snapshot and excel_voltage_snapshot because the audit found discrepancies.
- Speed and temperature are recording-level Excel metadata repeated across its windows; treat them as recording-level context, not independently sampled 100 ms sensor values.
- Vibration features remain in uncalibrated dataset units. Do not compare them directly with physical vibration standards.
- REVIEW and FLAG windows are preserved in separate files; no original source data is deleted.

## Files
- FAIR_all_windows_with_quality_and_raw_electrical.csv
- FAIR_exploratory_model_dataset_PASS_only.csv
- FAIR_review_windows_separate.csv
- FAIR_flagged_windows_quarantined.csv
- FAIR_model_data_phase_summary.csv
- prepare_fair_model_data.py