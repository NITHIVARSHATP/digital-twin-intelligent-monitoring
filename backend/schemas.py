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
