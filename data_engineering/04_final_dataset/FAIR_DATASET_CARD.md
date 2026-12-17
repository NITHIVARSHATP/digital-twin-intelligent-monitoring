# F.A.I.R. Preprocessed Dataset — Dataset Card

## Dataset source and scope
- Source: F.A.I.R. open dataset of brushed DC motor faults.
- Local source folder: `Dataset/FAIR_DC_MOTOR/`
- Experimental stages:
  1. `01-Start 3V`
  2. `02-Change 5V`
  3. `03-Re_start 3V`
  4. `04-Change 5V`
- These phase names describe experiment stages. They are **not independently verified fault-class labels**.

## Extracted data
- Recordings: 377
- Window duration: 0.1 seconds
- Sampling frequency: 51,200 Hz
- Samples per window: 5,120
- Extracted windows: 7,540
- Windows per recording: 20
- Vibration amplitudes remain in stored scale. Physical sensor calibration has not been verified.

## Candidate model inputs
### Window-level vibration features
1. `vibration_rms`
2. `vibration_peak_abs`
3. `vibration_crest_factor`
4. `vibration_dominant_frequency_hz`
5. `vibration_band_power_0_4000_hz`
6. `vibration_band_power_4000_8000_hz`
7. `vibration_band_power_8000_16000_hz`
8. `vibration_band_power_16000_25600_hz`

### Recording-level operating measurements
1. `speed_rpm`
2. `Current`
3. `Voltage`
4. `temp_mot`
5. `temp_amb`

Recording-level measurements are repeated across the windows belonging to each recording. They must not be treated as independently sampled 100 ms measurements.

`vibration_std` is retained in the extracted CSV for audit purposes but excluded as a separate model input because it is numerically equivalent to `vibration_rms` for the current mean-centred calculation.

## Validation results
- 377/377 recordings extracted successfully.
- 7,540 windows.
- 0 extraction errors.
- 0 duplicate recording-window pairs.
- 0 missing or non-finite values in the 13 candidate model inputs.
- 0 Excel/HDF5 filename mismatches in the extraction audit.
- RMS and standard deviation maximum absolute difference: approximately `3.55e-15`.

## Evaluation splits
### Random recording-group split
- Train: 301 recordings, 6,020 windows.
- Test: 76 recordings, 1,520 windows.
- Recording overlap: 0.
- Use as a recording-group holdout baseline.

### Chronological holdout
- Train: 301 earlier recordings, 6,020 windows.
- Test: 76 latest recordings, 1,520 windows.
- Latest train timestamp: `2020-12-02 17:55:00.432000`.
- Earliest test timestamp: `2020-12-02 17:55:04.830000`.
- Recording overlap: 0.
- Test recordings are all from `04-Change 5V`; training contains 11 recordings from that phase and all recordings from the first three phases.
- Interpret this as a later-time holdout within the final experimental stage, not as a balanced test across all phases or proof of generalisation to other motors.

Both split versions are retained. The scaler for each split is fitted on its training portion only.

## Important limitations
- No independently confirmed supervised fault labels have been established from the phase names.
- The dataset represents one motor experiment; cross-motor generalisation is not established.
- Vibration values have not been converted to calibrated physical acceleration units.
- Remaining Useful Life (RUL), 24–72 hour warning capability, and specific fault diagnosis have not been validated.
- The chronological test distribution differs from training because it contains only the later portion of the final 5V phase.

## Output files
The `04_final_dataset` folder contains:
- `FAIR_preprocessed_all.csv`
- `FAIR_train.csv`
- `FAIR_test.csv`
- `FAIR_train_scaled.csv`
- `FAIR_test_scaled.csv`
- `FAIR_recording_split.csv`
- `FAIR_scaler.joblib`
- `FAIR_chrono_train.csv`
- `FAIR_chrono_test.csv`
- `FAIR_chrono_train_scaled.csv`
- `FAIR_chrono_test_scaled.csv`
- `FAIR_chrono_recording_split.csv`
- `FAIR_chrono_scaler.joblib`

Validation reports are stored in `03_validation_reports`.
