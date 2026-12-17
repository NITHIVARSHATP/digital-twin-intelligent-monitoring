# Phase 1 Temperature and Operating-Context Adjustment Study

## Scope
- Phase 1 (01-Start 3V), 161 recording-level observations.
- Each recording is represented by medians of its PASS windows.
- This is exploratory association analysis, not a causal experiment.

## Rank correlations
| variable               |   spearman_vs_vibration_rms |   spearman_vs_recording_order |
|:-----------------------|----------------------------:|------------------------------:|
| recording_motor_temp   |                      0.7979 |                        0.9991 |
| recording_ambient_temp |                      0.6528 |                        0.8971 |
| Current                |                     -0.5358 |                       -0.7671 |
| Voltage                |                     -0.2926 |                       -0.2855 |
| recording_speed_rpm    |                     -0.3734 |                       -0.4410 |

## Residual trend diagnostics
| model                              |   residual_spearman_vs_recording_order |   residual_median |   residual_mad |
|:-----------------------------------|---------------------------------------:|------------------:|---------------:|
| temperature_only                   |                                 0.2519 |           -0.0096 |         0.0514 |
| temperature_plus_operating_context |                                 0.1619 |            0.0024 |         0.0538 |

## Key limitation
Motor temperature and recording order may be strongly correlated in this single experiment. If temperature rises as the experiment progresses, the dataset cannot cleanly separate thermal warm-up effects from time-dependent mechanical degradation. Regression adjustment does not establish causality and may remove part of a genuine degradation signal if temperature is itself downstream of changing motor condition.

## Recommendation
- Do not interpret temperature-adjusted residuals as a validated degradation index yet.
- Treat motor temperature as context in the monitoring system.
- Prefer repeated healthy runs at comparable operating conditions, or independent health/fault labels, to distinguish normal warm-up from deterioration.
- Continue with a transparent baseline monitor and clearly label warnings as anomalous behaviour, not confirmed faults.
