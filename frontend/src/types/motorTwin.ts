/** TypeScript contracts mirroring Phase 9 FastAPI Pydantic schemas. */

export interface TelemetrySnapshot {
  vibration_rms: number;
  vibration_peak_abs: number;
  vibration_crest_factor: number;
  vibration_dominant_frequency_hz: number;
  vibration_band_power_0_4000_hz: number;
  vibration_band_power_4000_8000_hz: number;
  vibration_band_power_8000_16000_hz: number;
  vibration_band_power_16000_25600_hz: number;
  speed_rpm: number;
  Current: number;
  Voltage: number;
  temp_mot: number;
  temp_amb: number;
}

export interface PersistenceStatus {
  persistence_state: string;
  alert_active: boolean;
  consecutive_anomalous: number;
  consecutive_normal: number;
  recent_anomalous_count: number;
  recent_window_count: number;
  total_windows_seen: number;
}

export type OperatingRegimeCode =
  | "3V_REGIME"
  | "5V_REGIME"
  | "LOW_OR_ZERO_POWER"
  | "UNKNOWN_OR_TRANSITION_REGIME";

export interface OperatingRegimeInfo {
  regime: OperatingRegimeCode | string;
  voltage_v: number;
  current_a: number;
  speed_rpm: number | null;
  matches_3v_reference_regime: boolean;
  context_note: string;
}

export interface VibrationDeviationItem {
  feature: string;
  feature_category: "vibration_mechanical";
  feature_space: "log1p" | "original";
  observed_value: number;
  reference_median: number;
  robust_z: number;
  abs_robust_z: number;
  direction: string;
}

export interface OperatingContextChangeItem {
  feature: string;
  feature_category: "operating_context";
  unit: string;
  observed_value: number;
  reference_median: number;
  robust_z: number;
  abs_robust_z: number;
  direction: string;
}

export interface AssessmentResponse {
  stream_id: string;
  data_mode: string;
  scenario_id?: string | null;
  phase?: string | null;
  recording?: string | null;
  window_index?: number | null;
  event_timestamp?: string | null;
  model_name: string;
  feature_group: string;
  normality_score: number;
  threshold: number;
  calibration_min_anchor: number;
  score_margin: number;
  is_anomalous: boolean;
  prediction: number;
  provisional_category: string;
  alert_interpretation: string;
  actionable_escalation: boolean;
  plain_english_summary: string;
  telemetry?: TelemetrySnapshot | null;
  persistence: PersistenceStatus;
  operating_regime: OperatingRegimeInfo;
  vibration_deviations: VibrationDeviationItem[];
  operating_context_changes: OperatingContextChangeItem[];
  recommendations: string[];
}

export interface SessionStateResponse {
  stream_id: string;
  data_mode: string;
  status: "active" | "closed";
  created_at: string;
  last_updated_at: string;
  closed_at?: string | null;
  windows_processed: number;
  history_count: number;
  alert_active: boolean;
  persistence_state: string;
}

export interface MotorStatusResponse {
  stream_id: string;
  stream_status: "active" | "closed";
  assessment: AssessmentResponse;
}

export interface HistoryResponse {
  stream_id: string;
  count: number;
  items: AssessmentResponse[];
}

export interface ForecastResponse {
  feature: "vibration_rms" | "vibration_peak_abs";
  model_name: string;
  beats_persistence_on_validation: boolean;
  lookback_windows: number;
  horizon_steps: number[];
  last_observed_value: number;
  predicted: number[];
  lower_band: number[];
  upper_band: number[];
  unit_note: string;
  is_rul_prediction: false;
  early_warning: { warning_level: string; warning_message: string; threshold_value: number };
}

export interface ScenarioInfoResponse { scenario_id: string; name: string; description: string; data_mode: "synthetic_controlled"; }
export interface ProducerStatusResponse {
  producer_id: string;
  stream_id: string | null;
  source_type: "historical_fair" | "synthetic_controlled";
  scenario_id: string | null;
  seed: number | null;
  producer_status: "ready" | "starting" | "running" | "paused" | "stopped" | "completed" | "error";
  stream_status: "active" | "closed" | "unknown" | null;
  speed: number;
  windows_enqueued: number;
  windows_submitted: number;
  max_windows: number | null;
  last_error: string | null;
  started_at: string | null;
  updated_at: string;
}
export interface StartSimulationRequest { scenario: string; producer_id?: string; stream_id?: string; seed?: number; speed?: number; max_windows?: number; }

export interface ReplayPhaseSummary {
  phase: string;
  recordings: number;
  windows: number;
}

export interface ReplayCatalogResponse {
  dataset_name: string;
  total_recordings: number;
  total_windows: number;
  window_duration_ms: number;
  phases: ReplayPhaseSummary[];
  note: string;
}

export interface StartReplayRequest {
  producer_id?: string;
  stream_id?: string;
  speed?: number;
  max_windows?: number;
}

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
  timestamp: string;
}

export interface ReadinessResponse {
  ready: boolean;
  model_name?: string | null;
  feature_group?: string | null;
  threshold?: number | null;
  environment: Record<string, string>;
  detail: string;
}

export type TwinVisualState =
  | "NORMAL"
  | "TRANSIENT_DEVIATION"
  | "PERSISTENT_ALERT_ACTIVE"
  | "RECOVERY"
  | "PERSISTENT_ALERT_CLEARED";

export type StreamLifecycleState =
  | "INITIAL_LOADING"
  | "BACKEND_UNAVAILABLE"
  | "NO_STREAM_SELECTED"
  | "STREAM_EMPTY"
  | "STREAM_ACTIVE_RECEIVING"
  | "STREAM_ACTIVE_STALE"
  | "STREAM_CLOSED"
  | "STREAM_RESET"
  | "INVALID_DATA"
  | "ASSESSMENT_ERROR";
