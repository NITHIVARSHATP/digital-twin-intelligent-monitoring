# F.A.I.R. Degradation Pattern Analysis

## Scope and method
- Source: PASS-only prepared windows (5,292 windows).
- Aggregated to 275 recordings using mean vibration RMS across available PASS windows.
- REVIEW and FLAG windows were not included in these primary plots.
- Vibration RMS is in uncalibrated dataset units.
- This is exploratory analysis, not proof of a fault or remaining useful life.

## Phase summary
| phase          |   pass_recordings |   mean_vibration_rms |   median_vibration_rms |   mean_current |   mean_voltage |   mean_rpm |   mean_motor_temp |
|:---------------|------------------:|---------------------:|-----------------------:|---------------:|---------------:|-----------:|------------------:|
| 01-Start 3V    |               161 |                1.045 |                  1.026 |          1.569 |          2.963 |   7889.473 |            33.925 |
| 02-Change 5V   |                66 |                3.038 |                  3.073 |          2.607 |          4.864 |   9781.890 |            53.524 |
| 03-Re_start 3V |                39 |                1.505 |                  1.486 |          1.518 |          2.983 |   7898.617 |            39.114 |
| 04-Change 5V   |                 9 |                3.496 |                  3.313 |          2.601 |          4.849 |  10160.200 |            44.623 |

## Interpretation and limitations
- The experiment changes operating voltage between phases, so raw vibration differences across phases cannot be attributed solely to deterioration.
- Phase 4 has only 9 PASS recordings out of 87 original recordings; most Phase 4 windows were flagged for vibration rail saturation. Its PASS-only trend is therefore highly selected and cannot represent the full late Phase 4 behaviour.
- Phase 2 also has a substantial number of flagged recordings, so its PASS-only subset may be biased.
- The 3V phases have more reliable vibration coverage and can support baseline/within-regime analysis, but phase-to-phase differences still include elapsed-time and operating-history effects.
- Current, voltage and speed relationships differ by phase. A single pooled correlation would confound operating regime with condition.
- The dataset does not provide independent ground-truth fault labels. Do not train a supervised multi-class fault classifier using phase names as labels.
- A degradation indicator may be explored, but it must be normalised for operating conditions and validated without leakage between windows from the same recording.

## Within-phase Pearson correlations
| phase          | feature      |   pearson_r |   recordings |
|:---------------|:-------------|------------:|-------------:|
| 01-Start 3V    | current_mean |      -0.597 |          161 |
| 01-Start 3V    | voltage_mean |      -0.231 |          161 |
| 01-Start 3V    | rpm          |      -0.402 |          161 |
| 01-Start 3V    | motor_temp   |       0.672 |          161 |
| 01-Start 3V    | ambient_temp |       0.648 |          161 |
| 02-Change 5V   | current_mean |       0.739 |           66 |
| 02-Change 5V   | voltage_mean |       0.774 |           66 |
| 02-Change 5V   | rpm          |       0.166 |           66 |
| 02-Change 5V   | motor_temp   |       0.143 |           66 |
| 02-Change 5V   | ambient_temp |       0.192 |           66 |
| 03-Re_start 3V | current_mean |       0.816 |           39 |
| 03-Re_start 3V | voltage_mean |       0.639 |           39 |
| 03-Re_start 3V | rpm          |       0.798 |           39 |
| 03-Re_start 3V | motor_temp   |      -0.149 |           39 |
| 03-Re_start 3V | ambient_temp |      -0.152 |           39 |
| 04-Change 5V   | current_mean |       0.448 |            9 |
| 04-Change 5V   | voltage_mean |      -0.703 |            9 |
| 04-Change 5V   | rpm          |       0.064 |            9 |
| 04-Change 5V   | motor_temp   |       0.417 |            9 |
| 04-Change 5V   | ambient_temp |       0.472 |            9 |

## Recommended next modelling step
1. Establish a baseline using reliable 3V data and operating-condition-aware features.
2. Compare a transparent statistical baseline (robust z-score/control limits) with one unsupervised detector such as Isolation Forest.
3. Split validation by recording or chronological blocks, never randomly by individual windows.
4. Treat REVIEW windows as sensitivity-analysis data and FLAG windows as quarantined.
5. Do not claim prediction of exact failure time or RUL from this dataset.

## Output files
- FAIR_recording_level_degradation_data.csv
- FAIR_degradation_phase_summary.csv
- FAIR_within_phase_correlations.csv
- 01_chronological_vibration_trend.png
- 02_phase_vibration_boxplot.png
- 03_operating_condition_relationships.png