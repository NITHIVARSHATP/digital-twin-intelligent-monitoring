# F.A.I.R.-Based Digital Twin and AI-Driven Predictive Maintenance Prototype

This repository contains a software prototype for brushed DC motor condition monitoring using the F.A.I.R. motor dataset. It combines a frozen Isolation Forest anomaly model, a stateful condition-assessment service, historical replay and synthetic simulation, short-horizon vibration forecasts, and a React dashboard.

The prototype processes recorded feature windows. It is not connected to a physical motor, and its outputs are not validated fault diagnoses, calibrated motor-health scores, or Remaining Useful Life estimates.

## Objectives

- Assess whether a telemetry window differs from the selected F.A.I.R. reference condition.
- Track transient and persistent deviations using the existing condition-assessment logic.
- Preserve stream and data-source identity across dashboard pages.
- Explore backend-controlled synthetic scenarios and historical F.A.I.R. replay.
- Present short-horizon vibration trends with their measured evaluation limitations.

## Architecture

```text
F.A.I.R. processed windows ──> Phase 7 Isolation Forest ──> Phase 8 assessment
                                                          │
Simulation / historical replay ──> Phase 10 producer ──> Phase 9 FastAPI streams
                                                          │
                React + TypeScript dashboard <────────────┘
                  Overview · Digital Twin · Telemetry · AI
                  Insights · Forecasting · Simulation · Replay
```

- **Data engineering:** source inspection, 100 ms vibration feature extraction, validation, scaling and recording-separated splits are under `data_engineering/`.
- **Phase 7 anomaly detection:** the selected frozen model bundle and evaluation outputs are under `models/anomaly_detection/experiment_05/outputs/phase7_evaluation/`.
- **Phase 8 condition assessment:** `predictive_maintenance/` loads the selected model and adds persistence state, operating-regime context, feature deviations and backend recommendations.
- **Phase 9 API and streams:** `backend/app.py`, `backend/state.py`, `backend/schemas.py` and `backend/routers/` provide health/readiness, per-stream assessment, history, explanation, recommendation and forecast routes.
- **Phase 10 producers:** `controlled_simulation/` contains allowlisted synthetic scenarios; `historical_replay/` reads the processed F.A.I.R. dataset; `stream_integration/` sends both producer types through the Phase 9 API.
- **Phase 11 Digital Twin:** `frontend/src/components/digital-twin/` provides the software visualization driven by the selected stream assessment. It is not a physical plant connection.
- **Phase 12 dashboard and orchestration:** `frontend/src/App.tsx` hosts Overview, Digital Twin, Telemetry & Trends, AI Intelligence, Explainable Insights, Forecasting, Simulation Lab and Historical Replay. `backend/orchestration.py` and `backend/routers/orchestration.py` expose producer lifecycle operations.

## Dataset and feature engineering

The active dataset is the open F.A.I.R. brushed DC motor dataset. Its dataset card is `data_engineering/04_final_dataset/FAIR_DATASET_CARD.md`.

- The processed set contains **377 recordings and 7,540 windows**. Each recording contributes 20 windows of 100 ms, with 5,120 samples per window at 51,200 Hz.
- Four experiment-stage names are present: `01-Start 3V`, `02-Change 5V`, `03-Re_start 3V` and `04-Change 5V`. They describe experiment stages and are not independently verified fault labels.
- Eight vibration features are available: RMS, absolute peak, crest factor, dominant frequency, and four band powers spanning 0–4, 4–8, 8–16 and 16–25.6 kHz.
- Five operating-context fields—speed, current, voltage, motor temperature and ambient temperature—are recording-level measurements repeated across windows. They are not independent 100 ms measurements.
- The selected Isolation Forest uses the eight vibration features. The four band powers use `log1p` transformations in the model input. The five operating-context fields are kept separate for interpretation.
- Stored vibration amplitudes have not been verified as calibrated physical acceleration. The chronological holdout is not balanced across experiment stages and does not establish generalization to other motors.

The replay catalog reports processed feature windows, not raw waveforms. The replay endpoint does not select an individual phase or recording; replay follows the backend dataset order.

## Phase 7: Isolation Forest

The active algorithm is **Isolation Forest**, configuration `G3_VIB_ONLY_8_LOG`, referenced to `01-Start 3V`. Its decision threshold is `-0.04868251483121897`; higher decision scores indicate more normal observations. The score is not a probability or health percentage.

The selected bundle is loaded from:

`models/anomaly_detection/experiment_05/outputs/phase7_evaluation/phase7_selected_model_bundle.joblib`

The model is treated as frozen by the application. The Phase 8 regression suite checks prediction parity and verifies the selected bundle SHA-256.

## Phase 8: condition assessment

`predictive_maintenance/condition_assessment.py` wraps the model score with threshold/margin interpretation, an operating-regime assessment, persistence tracking, separated vibration/context deviations and recommendations. Persistent alert state follows backend persistence logic. These outputs describe statistical deviations from the configured reference; they do not identify a verified physical fault.

## Phase 9: FastAPI backend

The ASGI application is `backend.app:app`. Key routes include:

- `GET /health` and `GET /ready`
- `GET /api/v1/streams`
- `POST /api/v1/streams`
- `GET /api/v1/streams/{stream_id}`
- `GET /api/v1/streams/{stream_id}/status`, `/api/v1/streams/{stream_id}/history`, `/api/v1/streams/{stream_id}/explanations` and `/api/v1/streams/{stream_id}/recommendations`
- `POST /api/v1/streams/{stream_id}/assess`
- `GET /api/v1/streams/{stream_id}/forecast?feature=vibration_rms`
- `GET /api/v1/orchestration/scenarios` and `/replay/catalog`
- `POST /api/v1/orchestration/simulation/start` and `/api/v1/orchestration/replay/start`
- `GET /api/v1/orchestration/producers` and `GET /api/v1/orchestration/producers/{producer_id}`
- `POST /api/v1/orchestration/producers/{producer_id}/pause`, `/resume`, `/stop` and `/reset`

Producer status and stream status are separate concepts. The default backend address is `http://127.0.0.1:8000`.

## Phase 10: simulation and historical replay

Controlled simulation offers six backend-defined scenarios. Its generated telemetry is synthetic and is labelled as such in the dashboard. Historical replay submits existing processed F.A.I.R. feature windows through the same Phase 9 stream API and is labelled historical F.A.I.R. data. The frontend does not generate either source’s telemetry.

Both producer types support backend-managed start, pause, resume, stop and reset. Reset preserves a stream ID when the stream remains active; after stop/close, reset reserves a new ID that becomes an active stream when resumed.

## Phase 11: Digital Twin

The Digital Twin page is a 2D software representation driven by the currently selected stream’s assessment and telemetry. It visualizes the software state; it does not represent a validated physical motor model or direct sensor connection.

## Phase 12: dashboard and forecasting

The dashboard shares the selected stream across Overview, Digital Twin, Telemetry & Trends, AI Intelligence, Forecasting and Explainable Insights. Simulation Lab and Historical Replay can select their backend-returned stream IDs.

Forecasting uses a five-window, 500 ms horizon. The selected RMS model is Persistence; the selected absolute-peak model is Moving Average `k=5`. The checked evaluation report records validation results:

| Feature | Selected model | Validation MAE | Validation RMSE | Holdout interval coverage |
| --- | --- | ---: | ---: | ---: |
| Vibration RMS | Persistence | 0.2848 | 0.9880 | 19.34% |
| Vibration peak absolute | Moving Average `k=5` | 1.6898 | 5.8790 | 70.79% |

The uncertainty intervals target 80% nominal coverage; both observed holdout figures are below target. The holdout reflects distribution shift under 5V operation. These short-horizon forecasts are trend estimates, not reliable early fault prediction or RUL.

## Repository structure

```text
backend/                  FastAPI application, schemas, stream state and orchestration
controlled_simulation/    Backend-defined synthetic scenarios
historical_replay/        Processed F.A.I.R. dataset replay engine
stream_integration/       Backend API client and producer bridges
predictive_maintenance/   Phase 7 inference wrapper and Phase 8 assessment
forecasting/              Forecast service, evaluation report and selected bundle
models/                   Frozen anomaly model and evaluation artifacts
data_engineering/         Dataset documentation, feature specs, splits and reports
frontend/                 React/Vite app, dashboard pages, tests and package lock
scripts/                  Project analysis and validation utilities
Documents/                Project source documents
```

Test suites are kept next to the code they cover: `backend/test_api.py`, `backend/test_phase12_orchestration.py`, `backend/test_orchestration.py`, `predictive_maintenance/test_phase8.py`, `forecasting/test_forecasting.py`, `historical_replay/test_replay_engine.py`, `stream_integration/test_phase10.py`, and `frontend/src/__tests__/`.

The archived `motor_fault_project/` is not part of the active application. Its files appear as existing deletions in the working tree; do not use its commands to set up this project.

## Environment variables

No secret is required for local operation. All settings below are optional; defaults match the documented local setup.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MOTOR_TWIN_CORS_ORIGINS` | Empty (no browser origins allowed) | Comma-separated allowed browser origins. Set this for the Vite address before starting the backend. |
| `MOTOR_TWIN_LOOPBACK_URL` | `http://127.0.0.1:8000` | Backend URL used by simulation/replay bridges to submit windows. |
| `MOTOR_TWIN_LOG_LEVEL` | `INFO` | Backend log level. |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Frontend API base URL. Set before starting Vite only if the API uses a different address. |

The model, training-data and forecast-bundle paths are defined in `backend/config.py`; no local path variable is required for the default checkout layout. Do not place credentials in source files or commit local `.env` files.

`requirements.txt` pins the active runtime packages and their required dependency closure from the verified Python 3.12.6 environment. `requirements-dev.txt` includes that runtime set plus pytest and its test-runner dependencies. It is a project-specific set, not a freeze of unrelated packages from the developer environment.

Before starting the backend, allow the exact Vite origin in CORS. For the documented ports, set these values in the backend PowerShell window:

```powershell
$env:MOTOR_TWIN_LOOPBACK_URL = "http://127.0.0.1:8000"
$env:MOTOR_TWIN_CORS_ORIGINS = "http://127.0.0.1:5173,http://localhost:5173"
```

If FastAPI uses port `8010`, set `MOTOR_TWIN_LOOPBACK_URL` to `http://127.0.0.1:8010` and set `VITE_API_BASE_URL` to that same URL before starting Vite. Keep the CORS origins set to the frontend's actual address, such as `http://127.0.0.1:5173`.

These values are session-local and contain no credentials. The defaults do not require setting them.

## Windows PowerShell setup

Use Python 3.12. The project was verified with Python 3.12.6. Run these from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

If PowerShell blocks activation, do not change the machine execution policy; invoke the environment’s Python directly, for example `& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` and use that executable in place of `python` below.

### Start the backend

In a PowerShell window from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another PowerShell window, check startup:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/ready
```

### Install and start the frontend

In a separate PowerShell window:

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173/`. `npm.cmd` invokes the Windows command wrapper directly and avoids PowerShell’s `npm.ps1` execution-policy behavior. The Vite host and port match `frontend/vite.config.ts`.

The frontend lockfile is version 3. The checked commands were verified with Node.js 22.16.0 and npm 10.9.2; `package.json` does not currently declare a supported Node.js range.

### Run tests and build

From the repository root with the Python environment active:

```powershell
python -m pytest backend/test_api.py backend/test_phase12_orchestration.py backend/test_orchestration.py predictive_maintenance/test_phase8.py forecasting/test_forecasting.py historical_replay/test_replay_engine.py stream_integration/test_phase10.py
```

From `frontend/`:

```powershell
npm.cmd test
npm.cmd run build
```

The backend command exercises API, Phase 7/8 assessment, forecasting, orchestration, historical replay and stream-integration tests. The frontend build runs TypeScript project checks before Vite’s production bundle.

## Evaluation and limitations

The earlier backend verification was reported as **41 passing tests** and emitted three Pydantic protected-namespace warnings; no test-result record was found to independently verify that count. The latest F2 frontend run passed **9 tests across 5 files**. The Phase 8 suite checks exact score parity across all 7,540 processed windows and selected-model bundle integrity. The forecasting figures above come from `forecasting/artifacts/forecast_evaluation_report.json`.

Known limitations:

- The work is based on one motor experiment; generalization to other motors has not been established.
- Experiment stages are not verified fault labels, and physical fault diagnosis is not established.
- Stored vibration amplitudes are not confirmed calibrated physical units.
- No physical sensor, actuator or motor connection is implemented.
- The reference condition is `01-Start 3V`; operating context is reported separately.
- Historical replay uses processed feature windows, not raw waveforms, and does not offer phase/recording selection.
- Holdout uncertainty coverage is below the nominal 80% interval target for both forecast features.
- Browser-based responsive inspection is not part of the automated test suite.
