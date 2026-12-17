# Phase 1 Baseline Stability Investigation

## Scope
- Phase: 01-Start 3V only.
- 3,220 PASS windows aggregated into 161 recording-level observations.
- Early and late groups are the first and last quartiles (40 recordings each).
- Recording-level medians are used to reduce within-recording window dependence.

## Early versus late feature drift
| feature                             |   early_quartile_median |   late_quartile_median |   absolute_change |   percent_change |   spearman_vs_recording_order |
|:------------------------------------|------------------------:|-----------------------:|------------------:|-----------------:|------------------------------:|
| vibration_rms                       |                  0.9503 |                 1.1856 |            0.2354 |          24.7686 |                        0.8004 |
| vibration_std                       |                  0.9503 |                 1.1856 |            0.2354 |          24.7686 |                        0.8004 |
| vibration_crest_factor              |                  3.8734 |                 3.7297 |           -0.1437 |          -3.7106 |                       -0.0399 |
| vibration_peak_abs                  |                  3.6706 |                 4.5875 |            0.9169 |          24.9789 |                        0.5512 |
| vibration_band_power_0_4000_hz      |                  0.2086 |                 0.3226 |            0.1140 |          54.6589 |                        0.5617 |
| vibration_band_power_4000_8000_hz   |                  0.0735 |                 0.1012 |            0.0277 |          37.7029 |                        0.5487 |
| vibration_band_power_8000_16000_hz  |                  0.5265 |                 0.8319 |            0.3054 |          58.0036 |                        0.7666 |
| vibration_band_power_16000_26000_hz |                  0.0684 |                 0.1209 |            0.0525 |          76.7686 |                        0.4834 |
| Current                             |                  1.5835 |                 1.5527 |           -0.0308 |          -1.9479 |                       -0.7671 |
| Voltage                             |                  2.9637 |                 2.9628 |           -0.0009 |          -0.0307 |                       -0.2855 |
| recording_speed_rpm                 |               7909.2755 |              7866.4764 |          -42.7991 |          -0.5411 |                       -0.4410 |
| recording_motor_temp                |                 28.2312 |                37.1889 |            8.9578 |          31.7301 |                        0.9991 |
| recording_ambient_temp              |                 21.7058 |                21.8917 |            0.1859 |           0.8562 |                        0.8971 |

## Interpretation
- These are descriptive drift statistics, not evidence of a specific fault.
- A monotonic association with recording order can reflect warm-up, operating changes, sensor drift, or deterioration; this dataset alone does not identify the cause.
- Vibration features should be interpreted alongside current, voltage, speed and temperature.
- A single Phase 1 baseline may not be stationary. If several operating features drift together, a fixed global threshold is likely to produce false alarms.
- Phase 1 is one experiment phase, not a fully labelled healthy-life dataset.

## Next decision
Use the results to determine whether to:
1. define a time-adaptive baseline,
2. condition vibration on speed/current/voltage/temperature,
3. or restrict initial monitoring to stable operating segments.

Do not claim fault prediction or remaining useful life from this analysis.
