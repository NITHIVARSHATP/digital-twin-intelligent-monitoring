# F.A.I.R. Detector Comparison — Exploratory

## Split
- Phase 1 baseline only.
- Training: 120 complete recordings, 2400 windows.
- Held-out: 41 complete recordings, 820 windows.
- No windows from a recording cross the train/validation boundary.

## Held-out baseline comparison
| method                                        |   threshold |   heldout_baseline_flag_rate |   training_flag_rate |
|:----------------------------------------------|------------:|-----------------------------:|---------------------:|
| Robust statistical feature deviation          |      4.5287 |                       0.4256 |               0.0100 |
| Isolation Forest (train-calibrated threshold) |      0.0871 |                       0.8061 |               0.0100 |
| Condition-aware Huber residual                |      0.1432 |                       0.5890 |               0.0100 |

## Phase transfer probe
| phase          |   windows |   recordings |   statistical_flag_rate |   isolation_forest_flag_rate |   condition_aware_flag_rate |   median_vibration_rms |   median_current |   median_voltage |   median_rpm | meaning                                                       |
|:---------------|----------:|-------------:|------------------------:|-----------------------------:|----------------------------:|-----------------------:|-----------------:|-----------------:|-------------:|:--------------------------------------------------------------|
| 01-Start 3V    |      3220 |          161 |                  0.1158 |                       0.2127 |                      0.1575 |                 1.0220 |           1.5698 |           2.9630 |    7888.8542 | Deviation from Phase 1 baseline; not a confirmed fault label. |
| 02-Change 5V   |      1196 |           66 |                  0.9967 |                       0.9992 |                      1.0000 |                 3.0678 |           2.6078 |           4.8822 |    9927.0279 | Deviation from Phase 1 baseline; not a confirmed fault label. |
| 03-Re_start 3V |       780 |           39 |                  0.9910 |                       0.9872 |                      0.9962 |                 1.4952 |           1.5245 |           3.0099 |    7929.3109 | Deviation from Phase 1 baseline; not a confirmed fault label. |
| 04-Change 5V   |        96 |            9 |                  1.0000 |                       1.0000 |                      1.0000 |                 3.2062 |           2.6156 |           4.8600 |   10244.8945 | Deviation from Phase 1 baseline; not a confirmed fault label. |

## Interpretation
- Thresholds are calibrated at the 99th percentile of training scores, not chosen from labelled fault data.
- Held-out flag rates estimate how often later Phase 1 baseline recordings are considered unusual by each detector.
- A low held-out flag rate is desirable for baseline stability, but it does not establish sensitivity to true faults.
- Phase 2/3/4 flag rates reflect departures from Phase 1 baseline and can be driven by voltage, speed, temperature, time history, or degradation.
- The condition-aware detector is a simple Huber regression of vibration RMS on raw current, voltage, recording RPM and motor temperature. It is a baseline comparator, not a validated causal correction.
- Phase 4 has only nine PASS recordings and severe saturation in most original recordings; interpret its results cautiously.
- No independent fault labels exist; do not report accuracy, precision, recall or fault-prediction success.

## Decision
Do not deploy any detector as a fault predictor yet. Use this comparison to select a candidate for further calibration and sensitivity analysis. A model that flags the held-out baseline excessively needs redesign before integration.
