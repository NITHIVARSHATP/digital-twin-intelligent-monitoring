"""Pydantic v2 request and response schemas for the Phase 9 FastAPI backend."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


BAND_POWER_KEYS = (
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
)


def _ensure_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite.")
    return val


class WindowInput(BaseModel):
    """Validated 100 ms feature window payload compatible with replay and synthetic streams."""

    model_config = ConfigDict(extra="allow")

    data_mode: str = Field(default="unspecified", description="Stream source tag (e.g. historical_fair, synthetic_controlled)")
    phase: Optional[str] = None
    recording: Optional[str] = None
    window_index: Optional[int] = None
    event_timestamp: Optional[str] = None

    # 8 vibration features (G3_VIB_ONLY_8_LOG)
    vibration_rms: float
    vibration_peak_abs: float
    vibration_crest_factor: float
    vibration_dominant_frequency_hz: float
    vibration_band_power_0_4000_hz: float
    vibration_band_power_4000_8000_hz: float
    vibration_band_power_8000_16000_hz: float
    vibration_band_power_16000_25600_hz: float

    # 5 operating-context features
    speed_rpm: float
    Current: float
    Voltage: float
    temp_mot: float
    temp_amb: float

    @field_validator(
        "vibration_rms",
        "vibration_peak_abs",
        "vibration_crest_factor",
        "vibration_dominant_frequency_hz",
        "vibration_band_power_0_4000_hz",
        "vibration_band_power_4000_8000_hz",
        "vibration_band_power_8000_16000_hz",
        "vibration_band_power_16000_25600_hz",
        "speed_rpm",
        "Current",
        "Voltage",
        "temp_mot",
        "temp_amb",
    )
    @classmethod
    def check_finite(cls, v: float, info: Any) -> float:
        return _ensure_finite(v, info.field_name)

    @field_validator(*BAND_POWER_KEYS)
    @classmethod
    def check_non_negative_band_power(cls, v: float, info: Any) -> float:
        if v < 0.0:
            raise ValueError(f"{info.field_name} cannot be negative (got {v}).")
        return v


class CreateStreamRequest(BaseModel):
    stream_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="Optional client-supplied stream identifier.",
    )
    data_mode: str = Field(default="unspecified", min_length=1, max_length=64)


class PersistenceStatus(BaseModel):
    persistence_state: str
    alert_active: bool
    consecutive_anomalous: int
    consecutive_normal: int
    recent_anomalous_count: int
    recent_window_count: int
    total_windows_seen: int


class OperatingRegimeInfo(BaseModel):
    regime: str
    voltage_v: float
    current_a: float
    speed_rpm: Optional[float] = None
    matches_3v_reference_regime: bool
    context_note: str


class VibrationDeviationItem(BaseModel):
    feature: str
    feature_category: Literal["vibration_mechanical"]
    feature_space: Literal["log1p", "original"]
    observed_value: float
    reference_median: float
    robust_z: float
    abs_robust_z: float
    direction: str


class OperatingContextChangeItem(BaseModel):
    feature: str
    feature_category: Literal["operating_context"]
    unit: str
    observed_value: float
    reference_median: float
    robust_z: float
    abs_robust_z: float
    direction: str


class TelemetrySnapshot(BaseModel):
    """All 13 original-unit input features preserved alongside assessment output."""

    vibration_rms: float
    vibration_peak_abs: float
    vibration_crest_factor: float
    vibration_dominant_frequency_hz: float
    vibration_band_power_0_4000_hz: float
    vibration_band_power_4000_8000_hz: float
    vibration_band_power_8000_16000_hz: float
    vibration_band_power_16000_25600_hz: float
    speed_rpm: float
    Current: float
    Voltage: float
    temp_mot: float
    temp_amb: float


class AssessmentResponse(BaseModel):
    stream_id: str
    data_mode: str
    scenario_id: Optional[str] = None
    phase: Optional[str] = None
    recording: Optional[str] = None
    window_index: Optional[int] = None
    event_timestamp: Optional[str] = None
    model_name: str
    feature_group: str
    normality_score: float
    threshold: float
    calibration_min_anchor: float
    score_margin: float
    is_anomalous: bool
    prediction: int
    provisional_category: str
    alert_interpretation: str
    actionable_escalation: bool
    plain_english_summary: str
    telemetry: Optional[TelemetrySnapshot] = None
    persistence: PersistenceStatus
    operating_regime: OperatingRegimeInfo
    vibration_deviations: list[VibrationDeviationItem]
    operating_context_changes: list[OperatingContextChangeItem]
    recommendations: list[str]


class SessionStateResponse(BaseModel):
    stream_id: str
    data_mode: str
    status: Literal["active", "closed"]
    created_at: str
    last_updated_at: str
    closed_at: Optional[str] = None
    windows_processed: int
    history_count: int
    alert_active: bool
    persistence_state: str


class MotorStatusResponse(BaseModel):
    stream_id: str
    stream_status: Literal["active", "closed"]
    assessment: AssessmentResponse


class HistoryResponse(BaseModel):
    stream_id: str
    count: int
    items: list[AssessmentResponse]


class ExplanationsResponse(BaseModel):
    stream_id: str
    provisional_category: str
    alert_interpretation: str
    plain_english_summary: str
    vibration_deviations: list[VibrationDeviationItem]
    operating_context_changes: list[OperatingContextChangeItem]


class RecommendationsResponse(BaseModel):
    stream_id: str
    provisional_category: str
    alert_interpretation: str
    actionable_escalation: bool
    plain_english_summary: str
    recommendations: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    timestamp: str


class ReadinessResponse(BaseModel):
    ready: bool
    model_name: Optional[str] = None
    feature_group: Optional[str] = None
    threshold: Optional[float] = None
    environment: dict[str, str] = Field(default_factory=dict)
    detail: str


# ── Phase 12 Orchestration Schemas (Additive) ────────────────────────


ProducerSourceType = Literal["historical_fair", "synthetic_controlled"]
ProducerStatus = Literal["ready", "starting", "running", "paused", "stopped", "completed", "error"]


class ScenarioInfoResponse(BaseModel):
    scenario_id: str
    name: str
    description: str
    data_mode: Literal["synthetic_controlled"] = "synthetic_controlled"


class ReplayPhaseSummary(BaseModel):
    phase: str
    recordings: int
    windows: int


class ReplayCatalogResponse(BaseModel):
    dataset_name: str
    total_recordings: int
    total_windows: int
    window_duration_ms: int = 100
    phases: list[ReplayPhaseSummary]
    note: str


class StartReplayRequest(BaseModel):
    producer_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    stream_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    speed: float = Field(default=2.0, ge=0.5, le=20.0)
    max_windows: Optional[int] = Field(default=None, ge=1, le=7540)


class StartSimulationRequest(BaseModel):
    producer_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    stream_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    scenario: str = Field(..., min_length=1, max_length=64)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    speed: float = Field(default=2.0, ge=0.5, le=20.0)
    max_windows: Optional[int] = Field(default=None, ge=1, le=5000)


class ProducerStatusResponse(BaseModel):
    producer_id: str
    stream_id: Optional[str] = None
    source_type: ProducerSourceType
    scenario_id: Optional[str] = None
    seed: Optional[int] = None
    producer_status: ProducerStatus
    stream_status: Optional[Literal["active", "closed", "unknown"]] = None
    speed: float
    windows_enqueued: int
    windows_submitted: int
    max_windows: Optional[int] = None
    last_error: Optional[str] = None
    started_at: Optional[str] = None
    updated_at: str


# ── Phase 12 Forecasting Schemas (Additive) ──────────────────────────


class ForecastPredictRequest(BaseModel):
    feature: Literal["vibration_rms", "vibration_peak_abs"]
    observations: list[float] = Field(..., min_length=1, max_length=250)


class ForecastEarlyWarning(BaseModel):
    threshold_value: float
    threshold_type: Literal["3V_reference_investigation_threshold"]
    is_failure_prediction: Literal[False] = False
    median_crossing_step: Optional[int] = None
    lower_bound_crossing_step: Optional[int] = None
    uncertainty_only_overlap: bool
    warning_level: Literal["none", "uncertainty_overlap", "median_crossing", "lower_bound_crossing"]
    warning_message: str


class ForecastResponse(BaseModel):
    feature: str
    model_name: str
    beats_persistence_on_validation: bool
    lookback_windows: int
    horizon_steps: list[int]
    last_observed_value: float
    predicted: list[float]
    lower_band: list[float]
    upper_band: list[float]
    unit_note: str
    is_rul_prediction: Literal[False] = False
    early_warning: ForecastEarlyWarning
