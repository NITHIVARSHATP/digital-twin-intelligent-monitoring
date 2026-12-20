# F.A.I.R.-Based Digital Twin and AI-Driven Predictive Maintenance Prototype

## Complete Project Report

### Project scope

This report describes the active repository implementation for brushed DC motor condition monitoring using the F.A.I.R. dataset. It covers the data pipeline, the frozen Isolation Forest model, condition assessment, API and stream architecture, forecasting, simulation and replay, dashboard, verification, reproducibility, and limitations.

The project is a software prototype based on recorded feature windows. It is not connected to a physical motor. Its outputs are not independently verified fault diagnoses, calibrated motor-health percentages, or Remaining Useful Life estimates.

## Abstract

This project implements a software-based monitoring pipeline for a brushed DC motor dataset. Raw experiment recordings are represented in a processed dataset of 377 recordings and 7,540 analysis windows. Each window represents 100 ms of vibration data sampled at 51.2 kHz. Eight vibration features feed a frozen Phase 7 Isolation Forest. Four band-power features are transformed with `log1p` before the saved scaler and model are applied. Phase 8 adds score interpretation, operating context, persistence state, statistical feature deviations, and backend-generated recommendations.

A FastAPI service exposes assessment, stream history, forecast, and producer orchestration routes. Backend-controlled synthetic scenarios and historical F.A.I.R. replay feed the same stream system. A React and TypeScript dashboard presents Overview, Digital Twin, Telemetry & Trends, AI Intelligence, Explainable Insights, Forecasting, Simulation Lab, and Historical Replay. Forecast evaluation demonstrates short-horizon trend estimation but also shows interval coverage below its 80% nominal target on the holdout. This report distinguishes implementation evidence from live browser verification, which remains outstanding.

## 1. Introduction

Motors and other industrial equipment can be monitored through vibration and operating measurements. Recorded data can support analysis of deviations from a reference condition, but a statistical deviation alone does not establish a physical fault.

The project brings together a dataset-processing pipeline, an unsupervised anomaly detector, stateful condition assessment, a stream-oriented API, short-horizon forecasts, controlled synthetic scenarios, historical replay, and a browser dashboard. Its intended use is an academic and engineering prototype for exploring condition-monitoring software workflows.

## 2. Objectives

The project aims to:

1. Process the available F.A.I.R. recordings into validated 100 ms feature windows.
2. Apply the selected Isolation Forest consistently using its saved model bundle and threshold.
3. Track transient and persistent statistical deviations while keeping operating context separate from model inputs.
4. Serve assessments and stream history through a documented FastAPI application.
5. Exercise the pipeline with backend-defined synthetic scenarios and historical replay.
6. Display telemetry, model evidence, forecasts, data provenance, and recommendations through a shared-stream dashboard.
7. Document experimental results and limitations without claiming physical motor validation.

## 3. Scope and assumptions

The active application uses the F.A.I.R. brushed DC motor recordings and their processed feature windows. The four phase names describe experiment stages; they are not independently verified fault labels. The model reference is `01-Start 3V`. Operation in other regimes is interpreted in context because the reference model does not have a separately validated 5V baseline.

The software can report statistical differences from the reference distribution. It cannot determine whether a difference was caused by a specific physical fault, predict the remaining life of a motor, or verify a maintenance action.

## 4. Dataset and data engineering

### 4.1 Source and coverage

The repository contains the F.A.I.R. source recordings under `Dataset/FAIR_DC_MOTOR/`. The processed dataset card is `data_engineering/04_final_dataset/FAIR_DATASET_CARD.md`.

| Experimental stage | Recordings | 100 ms windows |
| --- | ---: | ---: |
| `01-Start 3V` | 161 | 3,220 |
| `02-Change 5V` | 90 | 1,800 |
| `03-Re_start 3V` | 39 | 780 |
| `04-Change 5V` | 87 | 1,740 |
| **Total** | **377** | **7,540** |

Each recording contributes 20 windows. The vibration acquisition frequency is 51,200 Hz, giving 5,120 samples per 100 ms window. The source recordings and processed feature tables are preserved in the repository.

### 4.2 Features and preprocessing

The eight vibration features are:

- Vibration RMS.
- Absolute vibration peak.
- Crest factor.
- Dominant frequency.
- Four band powers covering 0–4 kHz, 4–8 kHz, 8–16 kHz, and 16–25.6 kHz.

Five additional fields describe operating context: speed, current, voltage, motor temperature, and ambient temperature. These values are recording-level measurements repeated across windows; they are not independent 100 ms samples.

The dataset card records successful extraction of all 377 recordings, 7,540 windows, no extraction errors, no duplicate recording-window pairs, no missing/non-finite values among the 13 candidate inputs, and no Excel/HDF5 filename mismatches. A separate `vibration_std` column is kept for audit purposes and is excluded as a separate model input because it is numerically equivalent to RMS for the current mean-centred calculation.

The chronological split is recording-separated: 241 earlier recordings for training, 60 for validation, and 76 latest recordings for holdout. The groups have no recording overlap. The holdout contains only the later portion of `04-Change 5V`, so it is a time-ordered distribution-shift evaluation rather than a phase-balanced or cross-motor test. Scalers are fitted on the training portion only.

### 4.3 Data quality and unit limits

The stored vibration amplitudes have not been confirmed as calibrated physical acceleration. Phase labels do not provide ground-truth fault classes. The data represents one motor experiment, and cross-motor generalization has not been established.

## 5. Phase 7: Isolation Forest anomaly detection

The deployed model is the saved **Isolation Forest** bundle with configuration **`G3_VIB_ONLY_8_LOG`** and reference phase **`01-Start 3V`**. It uses the eight vibration features. The four band-power values use `log1p`; transformed features are then passed through the saved scaler and model in the exact feature order defined by the bundle.

The threshold is **`-0.04868251483121897`**. Higher decision scores indicate more normal observations. A score below the threshold is marked anomalous. The score is neither probability nor confidence, and the dashboard does not convert it into a health percentage.

The selected bundle is located at:

`models/anomaly_detection/experiment_05/outputs/phase7_evaluation/phase7_selected_model_bundle.joblib`

The Phase 7 evaluation report records full coverage and finite scores for all 7,540 windows, completion of nested five-fold cross-validation, separation of explainability categories, and clean bundle reload. It does not provide supervised fault-class accuracy because independently verified fault labels are not available. The application loads the selected bundle read-only; model retraining or replacement is outside this project scope.

## 6. Phase 8: condition assessment

`predictive_maintenance/condition_assessment.py` combines the inference score with reference threshold interpretation, operating-regime classification, persistence tracking, feature deviations, and recommendations. The eight vibration deviations are separated from five operating-context changes; context fields do not become Isolation Forest inputs.

The backend distinguishes instantaneous anomaly flags from persistent alerts. The documented persistence trigger is three consecutive anomalous windows or four anomalous windows in a five-window sequence. Clearing requires three consecutive normal windows. Regime labels include 3V, 5V, low/zero power, and unknown/transition conditions. Regime interpretation does not change the Isolation Forest score or threshold.

The Phase 8 verification summary reports eight tests with zero failures or errors, exact score parity on 7,540/7,540 windows, threshold and score-margin checks, input validation, persistence behavior, regime handling, and separated feature-deviation reporting. It records the selected Phase 7 bundle SHA-256 as `19376B2B0DD1F2D50E2B25E62BECC8B19CA0A044D749530332D0A96E79218654`.

These outputs are statistical evidence relative to the 3V reference, not causal explanations or confirmed physical diagnoses. The 5V regime requires particular care because it is not the selected reference condition.

## 7. Phase 9: backend and stream architecture

The backend is a FastAPI ASGI application exposed as `backend.app:app`. `backend/config.py` identifies the selected model bundle, chronological training data, and forecast bundle. Application lifespan initialization loads the Phase 8 assessment engine and forecast service, then creates the stream and producer managers.

The API provides health/readiness, stream creation and listing, per-stream assessment, history, explanations, recommendations, and forecasts. Orchestration routes expose scenario and replay catalogs plus producer lifecycle operations. Representative routes include:

| Route | Purpose |
| --- | --- |
| `GET /health` | Process-level service health |
| `GET /ready` | Model readiness and runtime metadata |
| `GET /api/v1/streams` | List stream sessions |
| `POST /api/v1/streams` | Create a stream |
| `POST /api/v1/streams/{stream_id}/assess` | Submit and assess a feature window |
| `GET /api/v1/streams/{stream_id}/history` | Read stored stream history |
| `GET /api/v1/streams/{stream_id}/forecast?feature=vibration_rms` | Forecast from stream history |
| `GET /api/v1/orchestration/scenarios` | List synthetic scenarios |
| `GET /api/v1/orchestration/replay/catalog` | Read historical replay catalog |
| `POST /api/v1/orchestration/simulation/start` | Start controlled simulation |
| `POST /api/v1/orchestration/replay/start` | Start historical replay |
| `POST /api/v1/orchestration/producers/{producer_id}/{action}` | Pause, resume, stop, or reset a producer |

Producer lifecycle state and stream state are separate. Producer bridges submit windows to the backend API, and the returned stream ID is used by dashboard views. The frontend does not synthesize replay or simulation telemetry.

## 8. Phase 10: simulation and historical replay

### 8.1 Controlled synthetic simulation

The backend defines six allowlisted scenarios:

1. `synthetic_3v_nominal` — small fluctuations around the 3V training medians.
2. `synthetic_5v_nominal` — small fluctuations around the 5V training medians.
3. `synthetic_3v_vibration_ramp` — controlled increase in selected vibration values.
4. `synthetic_3v_transient_impulse` — a short peak/crest-factor impulse followed by return to baseline.
5. `synthetic_3v_to_5v_step` — a controlled operating-voltage transition.
6. `synthetic_low_power_dropout` — low-voltage and low-current acquisition scenario.

All generated values are **synthetic software-test data**. Scenario behavior is not a validated physical motor dynamic or verified fault class.

### 8.2 Historical F.A.I.R. replay

Replay uses the processed `FAIR_preprocessed_all.csv` data in chronological order. Its catalog covers all 377 recordings and 7,540 windows across the four stages listed in Section 4. Each emitted record represents one processed 100 ms feature window, not raw 51.2 kHz waveforms. The API supports playback speed and an optional window limit; it does not select individual phases or recordings.

Simulation and replay use backend-managed start, pause, resume, stop, and reset operations. Both are labelled by provenance in the interface, distinguishing **synthetic simulation data** from **historical F.A.I.R. replay data**.

## 9. Phase 11: Digital Twin visualization

The Digital Twin is a software visualization of the selected stream’s telemetry and assessment. It includes a 2D motor schematic and status, source provenance, selected telemetry, and assessment details. Its presentation does not model validated physical motor dynamics or connect to a sensor or actuator.

## 10. Phase 12: dashboard and forecasting

### 10.1 Dashboard

`frontend/src/App.tsx` hosts eight destinations: Overview, Digital Twin, Telemetry & Trends, AI Intelligence, Explainable Insights, Forecasting, Simulation Lab, and Historical Replay. The app keeps a global Simple/Technical setting and selected stream identity. The stream is passed to assessment, telemetry history, forecasting, and insight pages; simulation and replay can select the stream IDs returned by the backend.

Simple View prioritizes plain-language status, selected readings, backend explanations, recommendations, and provenance. Technical View exposes numerical Isolation Forest evidence, model metadata, detailed feature deviations, full telemetry, forecast values, and lifecycle details. Feature deviations are not described as feature importance or causal attribution.

### 10.2 Forecasting methodology

The saved forecast bundle uses a ten-window lookback and a five-window horizon. Each feature window is 100 ms, so the forecast horizon is 500 ms. The targets are vibration RMS and absolute peak. The selected model for RMS is Persistence; the selected model for peak is Moving Average `k=5`.

The evaluation split uses 241 training recordings, 60 validation recordings, and 76 holdout recordings, with no recording overlap. The holdout consists of recordings from `04-Change 5V`. Uncertainty intervals use empirical validation-residual quantiles targeting 80% nominal coverage.

| Forecast target | Selected model | Validation MAE | Validation RMSE | Holdout interval coverage |
| --- | --- | ---: | ---: | ---: |
| Vibration RMS | Persistence | 0.2848 | 0.9880 | 19.34% |
| Vibration absolute peak | Moving Average `k=5` | 1.6898 | 5.8790 | 70.79% |

Both holdout coverage results fall below the nominal 80% target. The RMS interval coverage is particularly low. These forecasts are short-horizon trend estimates and are not reliable early fault prediction or Remaining Useful Life.

## 11. Verification evidence

Verification evidence available in the repository and project session includes:

- **Dataset processing:** the dataset card reports 377 recordings, 7,540 windows, complete extraction, and no missing or non-finite candidate input values.
- **Phase 7 evaluation:** full 7,540-window coverage, complete nested five-fold validation checks, and successful selected-bundle reload are recorded in `phase7_evaluation_report.md`.
- **Phase 8 regression:** the verification summary reports 8 tests passing and verifies selected model parity and condition-assessment behavior.
- **Forecasting:** the checked evaluation report provides the split, selected methods, error metrics, uncertainty coverage, and limitations shown above.
- **F2 frontend:** the latest focused/full frontend test run reported 9 passing tests across 5 files. The production build and TypeScript project check passed.
- **Backend initialization:** using the Python 3.12.6 project environment, an in-process FastAPI lifespan check loaded the selected model and forecast bundle; `/health` and `/ready` returned HTTP 200 in that in-process test.
- **Backend test count:** an earlier report recorded 41 backend tests, but no result record was found to independently verify that total. It is not treated here as a currently verified count.

The in-process checks do not establish that the network server can bind to a Windows port. The subsequent Uvicorn attempt on `127.0.0.1:8000` failed with Windows error 10048. Later diagnostics found no listener or TCP state on that port. Checks for ports 8010 and 8011 found no current listener, but no server has been started on either port.

Browser-based visual and end-to-end verification has not been completed. Therefore responsive layouts, live stream switching, producer workflows, and frontend-to-backend connectivity remain unverified in an actual browser session.

## 12. Reproducible environment and commands

The documented environment uses Python 3.12; Python 3.12.6 is installed on the Windows computer. A separate `.venv-py312` environment was created and installed from `requirements.txt`. `pip check` reported no broken requirements. The older `.venv` was left unchanged. Runtime dependencies were installed; the development-only manifest has not been installed into this new environment.

From the repository root, the documented setup is:

```powershell
py -3.12 -m venv .venv-py312
.\.venv-py312\Scripts\python.exe -m pip install -r requirements.txt
```

The documented backend command is:

```powershell
.\.venv-py312\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

After the service starts, readiness is checked with:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/ready
```

The frontend setup in `frontend/` uses `npm.cmd ci` and `npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort`. Frontend tests and production build use `npm.cmd test` and `npm.cmd run build`. Backend tests are listed in `README.md` and `commands.txt`; the current `.venv-py312` contains runtime requirements only.

## 13. Current limitations and risks

1. The dataset represents one motor experiment; generalization to other motors is not established.
2. Experiment stages are not verified fault labels, and no confirmed physical fault diagnosis is produced.
3. Vibration amplitudes are not confirmed calibrated physical units.
4. The model reference is 3V. Regime-aware interpretation under 5V does not substitute for an independently validated 5V model/reference.
5. The chronological holdout is entirely from the final 5V stage and is not phase-balanced.
6. Forecast intervals miss their nominal 80% holdout coverage for both targets; RMS coverage is 19.34%.
7. Forecasting covers 0.5 seconds of vibration trend and does not estimate remaining useful life.
8. Synthetic scenarios are software inputs, not physical motor tests.
9. Historical replay contains processed windows rather than raw waveforms and has no phase/recording selector.
10. No physical sensors, actuators, or motor are connected.
11. Live browser verification has not been performed.
12. Uvicorn startup on port 8000 failed with Windows error 10048; alternate ports have not yet been tested by starting a server.

## 14. Recommended next work

1. Resolve the Windows bind failure by choosing an approved port and starting the backend once; verify real HTTP health and readiness responses.
2. Set the backend loopback environment variable and frontend API base URL consistently if a non-default port is used, without changing API contracts.
3. Start the frontend and perform manual browser verification at desktop, tablet, and 430 px mobile widths.
4. Verify live simulation and historical replay controls and confirm returned stream identity across dashboard pages.
5. Re-run the documented backend test suite in an environment containing `requirements-dev.txt`, then record actual test output and count.
6. Consider removing tracked cache/build metadata from source control only in a separately approved repository cleanup; this report does not alter those files.
7. Future model work should use independently validated labels, additional motors and operating conditions, calibrated sensors, and an independently justified reference strategy before claiming fault diagnosis or predictive-maintenance performance.

## 15. Conclusion

The repository contains an integrated software prototype that connects F.A.I.R. feature engineering, a frozen Isolation Forest, persistent condition assessment, stream APIs, synthetic simulation, historical replay, forecasting, and a multi-page dashboard. Its evaluation artifacts support a traceable experimental implementation and clearly expose important weaknesses, particularly dataset scope, uncalibrated values, unverified fault labels, and below-target forecast interval coverage.

The in-process backend initialization and model loading checks succeeded, and frontend automated verification passed. The project is not yet confirmed as a live browser demonstration because the actual backend server failed to bind to port 8000 and browser-based end-to-end checks remain outstanding.

## 16. Repository references

- Dataset description and split details: `data_engineering/04_final_dataset/FAIR_DATASET_CARD.md`
- Feature specification: `data_engineering/01_feature_specification/FAIR_feature_dictionary.csv`
- Phase 7 selected bundle and evaluation: `models/anomaly_detection/experiment_05/outputs/phase7_evaluation/`
- Phase 8 verification summary: `predictive_maintenance/outputs/phase8_verification_summary.md`
- Backend application and configuration: `backend/app.py`, `backend/config.py`, `backend/schemas.py`
- Assessment and inference: `predictive_maintenance/condition_assessment.py`, `predictive_maintenance/model_inference.py`
- Forecast bundle and report: `forecasting/artifacts/forecast_bundle.joblib`, `forecasting/artifacts/forecast_evaluation_report.json`
- Simulation and replay: `controlled_simulation/`, `historical_replay/`, `stream_integration/`
- Frontend pages and tests: `frontend/src/`, `frontend/src/__tests__/`
- Setup commands: `README.md`, `commands.txt`, `requirements.txt`, `requirements-dev.txt`
