"""
Thread-safe in-memory stream/session manager for the Phase 9 FastAPI backend.

Note on deployment scope:
  Sessions are process-local and stored in memory; they are lost on process
  restart, and this prototype assumes a single backend worker process.
"""

from __future__ import annotations

import copy
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from predictive_maintenance import ConditionAssessmentEngine, PersistenceAlertTracker


class BackendDomainError(Exception):
    """Base class for domain errors mapped to explicit HTTP responses."""


class ModelNotReadyError(BackendDomainError):
    """Raised when the Phase 8 engine failed to load or is not initialized."""


class StreamNotFoundError(BackendDomainError):
    """Raised when a requested stream_id does not exist."""


class StreamAlreadyExistsError(BackendDomainError):
    """Raised when attempting to create a stream_id that already exists."""


class StreamClosedError(BackendDomainError):
    """Raised when mutating a closed stream (assess or reset)."""


class StreamCapacityError(BackendDomainError):
    """Raised when active streams reach the configured maximum capacity."""


class NoAssessmentsError(BackendDomainError):
    """Raised when querying latest assessment/explanations on an empty stream."""


class InvalidWindowInputError(BackendDomainError):
    """Raised when window validation fails inside Phase 8 preprocessing."""


TELEMETRY_KEYS = (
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_plain_english_summary(result: dict[str, Any]) -> str:
    """Create a concise, non-technical summary without claiming confirmed fault causes."""
    interp = result["alert_interpretation"]
    regime = result["operating_regime"]["regime"]
    vib_devs = result.get("vibration_deviations", [])
    top_feat = vib_devs[0]["feature"] if vib_devs else "vibration channels"

    if interp == "WITHIN_3V_REFERENCE_BASELINE":
        return (
            "Vibration behaviour is within the 01-Start 3V reference baseline "
            f"under {regime} operation. No persistent anomaly alert is active."
        )
    if interp == "TRANSIENT_NON_PERSISTENT_DEVIATION":
        return (
            f"A brief or non-persistent deviation was observed (largest shift in {top_feat}) "
            "without meeting the persistence alert threshold."
        )
    if interp == "LOW_POWER_OR_ACQUISITION_CHECK":
        return (
            "Near-zero electrical input was detected. Check power supply, coast-down state, "
            "or sensor acquisition before interpreting vibration readings."
        )
    if interp == "PERSISTENT_DEVIATION_UNDER_5V_REGIME":
        return (
            f"Persistent statistical deviation from the 3V reference was observed during 5V operation "
            f"(top shifted feature: {top_feat}). This reflects higher-speed 5V operation relative to a 3V "
            "baseline and does not confirm motor damage; compare against a 5V reference before escalating."
        )
    if interp == "PERSISTENT_DEVIATION_UNKNOWN_REGIME":
        return (
            "Persistent statistical vibration deviation was observed outside steady 3V/5V voltage bands. "
            "Verify whether an operating setpoint transition is occurring."
        )
    return (
        f"Persistent statistical vibration deviation was detected under {regime} operation "
        f"(top shifted feature: {top_feat}). Cautious inspection is recommended; this is a "
        "deviation from the 01-Start 3V baseline rather than a confirmed fault class."
    )


class StreamSession:
    """Isolated per-stream state owning its own PersistenceAlertTracker and history."""

    def __init__(
        self,
        stream_id: str,
        data_mode: str,
        engine: ConditionAssessmentEngine,
        history_limit: int,
    ) -> None:
        self.stream_id = stream_id
        self.data_mode = data_mode
        self.engine = engine
        self.lock = threading.RLock()
        self.status: Literal["active", "closed"] = "active"
        now_iso = _utc_now_iso()
        now_mono = time.monotonic()
        self.created_at = now_iso
        self.last_updated_at = now_iso
        self.last_updated_mono = now_mono
        self.closed_at: Optional[str] = None
        self.closed_mono: Optional[float] = None
        self.latest_assessment: Optional[dict[str, Any]] = None
        self.history: deque[dict[str, Any]] = deque(maxlen=history_limit)
        self.windows_processed = 0

    def to_metadata(self) -> dict[str, Any]:
        with self.lock:
            if self.latest_assessment is not None:
                p = self.latest_assessment["persistence"]
                alert_active = bool(p["alert_active"])
                p_state = str(p["persistence_state"])
            else:
                alert_active = False
                p_state = "NORMAL"
            return {
                "stream_id": self.stream_id,
                "data_mode": self.data_mode,
                "status": self.status,
                "created_at": self.created_at,
                "last_updated_at": self.last_updated_at,
                "closed_at": self.closed_at,
                "windows_processed": self.windows_processed,
                "history_count": len(self.history),
                "alert_active": alert_active,
                "persistence_state": p_state,
            }


class StreamSessionManager:
    """
    Bounded in-memory registry of isolated motor monitoring streams.

    Loads ConditionAssessmentEngine once at startup and creates per-stream
    shallow copies via copy.copy(base_engine) with a fresh PersistenceAlertTracker.
    """

    def __init__(
        self,
        base_engine: Optional[ConditionAssessmentEngine],
        history_limit: int = 250,
        max_active_sessions: int = 32,
        max_total_sessions: int = 128,
        closed_session_ttl_seconds: float = 3600.0,
        abandoned_session_ttl_seconds: float = 7200.0,
    ) -> None:
        self._base_engine = base_engine
        self._history_limit = int(history_limit)
        self._max_active_sessions = int(max_active_sessions)
        self._max_total_sessions = int(max_total_sessions)
        self._closed_ttl = float(closed_session_ttl_seconds)
        self._abandoned_ttl = float(abandoned_session_ttl_seconds)
        self._registry_lock = threading.RLock()
        self._sessions: dict[str, StreamSession] = {}

    @property
    def is_ready(self) -> bool:
        return self._base_engine is not None

    def _require_engine(self) -> ConditionAssessmentEngine:
        if self._base_engine is None:
            raise ModelNotReadyError("Assessment model is not ready.")
        return self._base_engine

    def _new_isolated_engine(self) -> ConditionAssessmentEngine:
        base = self._require_engine()
        # Shallow copy shares immutable inference service, explainer, and calib_min,
        # while assigning an independent PersistenceAlertTracker instance per stream.
        copied = copy.copy(base)
        copied.tracker = PersistenceAlertTracker()
        return copied

    def _cleanup_expired_locked(self, now_mono: float) -> None:
        """Evict expired closed/abandoned sessions and enforce max_total_sessions."""
        to_delete = []
        for sid, sess in self._sessions.items():
            with sess.lock:
                if sess.status == "closed" and sess.closed_mono is not None:
                    if (now_mono - sess.closed_mono) >= self._closed_ttl:
                        to_delete.append(sid)
                elif sess.status == "active":
                    if (now_mono - sess.last_updated_mono) >= self._abandoned_ttl:
                        to_delete.append(sid)
        for sid in to_delete:
            del self._sessions[sid]

        if len(self._sessions) >= self._max_total_sessions:
            closed_sorted = sorted(
                (
                    (sess.closed_mono or sess.last_updated_mono, sid)
                    for sid, sess in self._sessions.items()
                    if sess.status == "closed"
                ),
                key=lambda item: item[0],
            )
            for _, sid in closed_sorted:
                if len(self._sessions) < self._max_total_sessions:
                    break
                del self._sessions[sid]

    def create_stream(
        self,
        stream_id: Optional[str] = None,
        data_mode: str = "unspecified",
    ) -> dict[str, Any]:
        self._require_engine()
        sid = stream_id or f"stream-{uuid.uuid4().hex[:12]}"

        with self._registry_lock:
            now_mono = time.monotonic()
            self._cleanup_expired_locked(now_mono)

            if sid in self._sessions:
                raise StreamAlreadyExistsError(f"Stream '{sid}' already exists.")

            active_count = sum(1 for s in self._sessions.values() if s.status == "active")
            if active_count >= self._max_active_sessions:
                raise StreamCapacityError(
                    f"Maximum active stream limit ({self._max_active_sessions}) reached."
                )

            if len(self._sessions) >= self._max_total_sessions:
                raise StreamCapacityError(
                    f"Maximum total stream capacity ({self._max_total_sessions}) reached."
                )

            session = StreamSession(
                stream_id=sid,
                data_mode=data_mode,
                engine=self._new_isolated_engine(),
                history_limit=self._history_limit,
            )
            self._sessions[sid] = session
            return session.to_metadata()

    def _get_session(self, stream_id: str) -> StreamSession:
        with self._registry_lock:
            sess = self._sessions.get(stream_id)
        if sess is None:
            raise StreamNotFoundError(f"Stream '{stream_id}' not found.")
        return sess

    def list_streams(self) -> list[dict[str, Any]]:
        with self._registry_lock:
            sessions = list(self._sessions.values())
        return [s.to_metadata() for s in sessions]

    def get_stream_metadata(self, stream_id: str) -> dict[str, Any]:
        return self._get_session(stream_id).to_metadata()

    def ingest_window(self, stream_id: str, record: dict[str, Any]) -> dict[str, Any]:
        self._require_engine()
        sess = self._get_session(stream_id)
        with sess.lock:
            if sess.status == "closed":
                raise StreamClosedError(f"Stream '{stream_id}' is closed.")
            payload = dict(record)
            if payload.get("data_mode") in (None, "unspecified") and sess.data_mode != "unspecified":
                payload["data_mode"] = sess.data_mode
            try:
                result = sess.engine.assess_window(payload)
            except ValueError as exc:
                raise InvalidWindowInputError(str(exc)) from exc

            result["stream_id"] = sess.stream_id
            result["scenario_id"] = payload.get("scenario_id")
            result["telemetry"] = {k: float(payload[k]) for k in TELEMETRY_KEYS}
            result["plain_english_summary"] = build_plain_english_summary(result)

            sess.latest_assessment = result
            sess.history.append(result)
            sess.windows_processed += 1
            sess.last_updated_at = _utc_now_iso()
            sess.last_updated_mono = time.monotonic()
            return result

    def get_latest(self, stream_id: str) -> dict[str, Any]:
        sess = self._get_session(stream_id)
        with sess.lock:
            if sess.latest_assessment is None:
                raise NoAssessmentsError(f"No windows assessed yet for stream '{stream_id}'.")
            return {
                "stream_id": sess.stream_id,
                "stream_status": sess.status,
                "assessment": sess.latest_assessment,
            }

    def get_history(self, stream_id: str, limit: int = 50) -> list[dict[str, Any]]:
        sess = self._get_session(stream_id)
        with sess.lock:
            items = list(sess.history)
        return items[-limit:] if limit > 0 else []

    def reset_stream(self, stream_id: str) -> dict[str, Any]:
        sess = self._get_session(stream_id)
        with sess.lock:
            if sess.status == "closed":
                raise StreamClosedError(f"Stream '{stream_id}' is closed.")
            sess.engine.reset()
            sess.latest_assessment = None
            sess.history.clear()
            sess.windows_processed = 0
            sess.last_updated_at = _utc_now_iso()
            sess.last_updated_mono = time.monotonic()
            return sess.to_metadata()

    def close_stream(self, stream_id: str) -> dict[str, Any]:
        sess = self._get_session(stream_id)
        with sess.lock:
            if sess.status != "closed":
                sess.status = "closed"
                now_iso = _utc_now_iso()
                sess.closed_at = now_iso
                sess.closed_mono = time.monotonic()
                sess.last_updated_at = now_iso
            return sess.to_metadata()
