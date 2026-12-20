"""
Thread-safe Phase 12 ProducerManager orchestrating existing Phase 10 bridges.

Reuses ReplayBackendBridge and SimulationBackendBridge directly, submitting
100 ms feature windows through the Phase 9 HTTP API (never bypassing it).
Assumes a single FastAPI worker process matching StreamSessionManager.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Union

import pandas as pd

from backend.state import BackendDomainError, StreamNotFoundError, StreamSessionManager
from controlled_simulation.scenarios import SCENARIO_CATALOG
from historical_replay.replay_engine import DEFAULT_DATASET
from stream_integration.api_client import BackendApiClient
from stream_integration.bridges import ReplayBackendBridge, SimulationBackendBridge


logger = logging.getLogger("motor_twin_backend.orchestration")

BridgeType = Union[ReplayBackendBridge, SimulationBackendBridge]

MIN_PLAYBACK_SPEED = 0.5
MAX_PLAYBACK_SPEED = 20.0


class ProducerNotFoundError(BackendDomainError):
    """Raised when a requested producer_id does not exist."""


class ProducerAlreadyExistsError(BackendDomainError):
    """Raised when attempting to start a duplicate producer_id or active stream_id."""


class ProducerCapacityError(BackendDomainError):
    """Raised when active producers reach the configured maximum capacity."""


class ProducerStateError(BackendDomainError):
    """Raised when an operation is invalid for the producer's current state."""


class InvalidScenarioError(BackendDomainError):
    """Raised when a requested scenario is not in the Phase 10 allowlist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_speed(speed: float) -> float:
    val = float(speed)
    if val < MIN_PLAYBACK_SPEED or val > MAX_PLAYBACK_SPEED:
        raise InvalidScenarioError(
            f"Playback speed must be between {MIN_PLAYBACK_SPEED} and {MAX_PLAYBACK_SPEED} (got {speed})."
        )
    return val


@dataclass
class ProducerEntry:
    producer_id: str
    source_type: str
    bridge: BridgeType
    api_client: BackendApiClient
    speed: float
    scenario_id: Optional[str] = None
    seed: Optional[int] = None
    max_windows: Optional[int] = None
    bound_stream_id: Optional[str] = None
    last_known_status: str = "ready"
    explicitly_stopped: bool = False
    started_at: Optional[str] = None
    updated_at: str = field(default_factory=_utc_now_iso)
    lock: threading.RLock = field(default_factory=threading.RLock)


class ProducerManager:
    """
    Bounded in-memory manager for Phase 10 replay and simulation bridges.

    Enforces:
      - Allowlisted synthetic scenarios (SCENARIO_CATALOG)
      - Standardised playback speed range [0.5, 20.0]
      - Bounded active/total producer counts
      - Explicit separation of producer_status vs backend stream_status
      - Safe reset (recreating a fresh bridge & stream_id if previously stopped)
      - Bounded thread shutdown on stop() and FastAPI lifespan exit
    """

    def __init__(
        self,
        session_manager: StreamSessionManager,
        loopback_url: str = "http://127.0.0.1:8000",
        request_deadline_seconds: float = 6.0,
        max_active_producers: int = 4,
        max_total_producers: int = 32,
        replay_csv_path: Path | str = DEFAULT_DATASET,
        api_client_factory: Optional[Callable[[], BackendApiClient]] = None,
    ) -> None:
        self._session_manager = session_manager
        self._loopback_url = loopback_url.rstrip("/")
        self._request_deadline_seconds = float(request_deadline_seconds)
        self._max_active_producers = int(max_active_producers)
        self._max_total_producers = int(max_total_producers)
        self._replay_csv_path = Path(replay_csv_path)
        self._api_client_factory = api_client_factory or (
            lambda: BackendApiClient(
                base_url=self._loopback_url,
                request_deadline_seconds=self._request_deadline_seconds,
            )
        )
        self._registry_lock = threading.RLock()
        self._producers: dict[str, ProducerEntry] = {}
        self._replay_catalog_cache: Optional[dict] = None

    def list_scenarios(self) -> list[dict]:
        """Return the allowlisted Phase 10 synthetic scenario catalog."""
        return [
            {
                "scenario_id": sid,
                "name": meta["name"],
                "description": meta["description"],
                "data_mode": "synthetic_controlled",
            }
            for sid, meta in SCENARIO_CATALOG.items()
        ]

    def get_replay_catalog(self) -> dict:
        """Read-only summary of phases, recording counts, and window counts."""
        with self._registry_lock:
            if self._replay_catalog_cache is not None:
                return self._replay_catalog_cache

        if not self._replay_csv_path.exists():
            raise FileNotFoundError(f"Replay dataset not found: {self._replay_csv_path}")

        df = pd.read_csv(self._replay_csv_path, usecols=["phase", "recording"])
        phases = []
        for phase_name, group in df.groupby("phase", sort=True):
            phases.append(
                {
                    "phase": str(phase_name),
                    "recordings": int(group["recording"].nunique()),
                    "windows": int(len(group)),
                }
            )
        catalog = {
            "dataset_name": self._replay_csv_path.name,
            "total_recordings": int(df["recording"].nunique()),
            "total_windows": int(len(df)),
            "window_duration_ms": 100,
            "phases": phases,
            "note": (
                "Chronological replay of processed 100 ms F.A.I.R. feature windows "
                "(not raw 51,200 Hz sensor waveforms)."
            ),
        }
        with self._registry_lock:
            self._replay_catalog_cache = catalog
        return catalog

    def _build_replay_bridge(
        self,
        api_client: BackendApiClient,
        speed: float,
        max_windows: Optional[int],
    ) -> ReplayBackendBridge:
        return ReplayBackendBridge(
            api_client=api_client,
            csv_path=self._replay_csv_path,
            speed=speed,
            max_windows=max_windows,
        )

    def _build_sim_bridge(
        self,
        api_client: BackendApiClient,
        scenario: str,
        seed: int,
        speed: float,
        max_windows: Optional[int],
    ) -> SimulationBackendBridge:
        return SimulationBackendBridge(
            api_client=api_client,
            scenario=scenario,
            speed=speed,
            seed=seed,
            max_windows=max_windows,
        )

    def _compute_producer_status(self, entry: ProducerEntry) -> str:
        if entry.bridge.last_error is not None:
            return "error"
        if entry.explicitly_stopped:
            return "stopped"
        if isinstance(entry.bridge, ReplayBackendBridge):
            raw = entry.bridge.engine.state
        else:
            raw = entry.bridge.simulator.state

        if raw == "running":
            return "running"
        if raw == "paused":
            return "paused"
        if raw == "error":
            return "error"
        if raw == "completed" or entry.bridge._limit_reached_event.is_set():
            return "completed"
        if raw == "stopped":
            return "stopped"
        return entry.last_known_status

    def _lookup_stream_status(self, stream_id: Optional[str]) -> Optional[str]:
        if not stream_id:
            return None
        try:
            return self._session_manager.get_stream_metadata(stream_id)["status"]
        except StreamNotFoundError:
            return "unknown"

    def _to_response(self, entry: ProducerEntry) -> dict:
        with entry.lock:
            p_status = self._compute_producer_status(entry)
            entry.last_known_status = p_status
            sid = entry.bridge.stream_id or entry.bound_stream_id
            err = entry.bridge.last_error
            return {
                "producer_id": entry.producer_id,
                "stream_id": sid,
                "source_type": entry.source_type,
                "scenario_id": entry.scenario_id,
                "seed": entry.seed,
                "producer_status": p_status,
                "stream_status": self._lookup_stream_status(sid),
                "speed": entry.speed,
                "windows_enqueued": int(entry.bridge.enqueued_count),
                "windows_submitted": int(entry.bridge.submitted_count),
                "max_windows": entry.max_windows,
                "last_error": str(err) if err is not None else None,
                "started_at": entry.started_at,
                "updated_at": _utc_now_iso(),
            }

    def _active_count_locked(self) -> int:
        count = 0
        for entry in self._producers.values():
            st = self._compute_producer_status(entry)
            if st in {"starting", "running", "paused"}:
                count += 1
        return count

    def _evict_if_full_locked(self) -> None:
        if len(self._producers) < self._max_total_producers:
            return
        removable = [
            (e.updated_at, pid)
            for pid, e in self._producers.items()
            if self._compute_producer_status(e) in {"stopped", "completed", "error"}
        ]
        removable.sort(key=lambda item: item[0])
        for _, pid in removable:
            if len(self._producers) < self._max_total_producers:
                break
            old = self._producers.pop(pid)
            try:
                old.api_client.close()
            except Exception:
                pass

    def _check_stream_id_conflict_locked(self, stream_id: Optional[str]) -> None:
        if not stream_id:
            return
        for entry in self._producers.values():
            if (entry.bridge.stream_id or entry.bound_stream_id) == stream_id:
                if self._compute_producer_status(entry) in {"starting", "running", "paused"}:
                    raise ProducerAlreadyExistsError(
                        f"Stream '{stream_id}' is already bound to active producer '{entry.producer_id}'."
                    )

    def _get_entry(self, producer_id: str) -> ProducerEntry:
        with self._registry_lock:
            entry = self._producers.get(producer_id)
        if entry is None:
            raise ProducerNotFoundError(f"Producer '{producer_id}' not found.")
        return entry

    def start_replay(
        self,
        producer_id: Optional[str] = None,
        stream_id: Optional[str] = None,
        speed: float = 2.0,
        max_windows: Optional[int] = None,
    ) -> dict:
        spd = _validate_speed(speed)
        pid = producer_id or f"replay-{uuid.uuid4().hex[:8]}"
        req_sid = stream_id or f"fair-{uuid.uuid4().hex[:8]}"

        with self._registry_lock:
            self._evict_if_full_locked()
            if pid in self._producers:
                raise ProducerAlreadyExistsError(f"Producer '{pid}' already exists.")
            self._check_stream_id_conflict_locked(req_sid)
            if self._active_count_locked() >= self._max_active_producers:
                raise ProducerCapacityError(
                    f"Maximum active producer limit ({self._max_active_producers}) reached."
                )
            if len(self._producers) >= self._max_total_producers:
                raise ProducerCapacityError(
                    f"Maximum total producer capacity ({self._max_total_producers}) reached."
                )

            api_client = self._api_client_factory()
            bridge = self._build_replay_bridge(api_client, spd, max_windows)
            entry = ProducerEntry(
                producer_id=pid,
                source_type="historical_fair",
                bridge=bridge,
                api_client=api_client,
                speed=spd,
                max_windows=max_windows,
                bound_stream_id=req_sid,
                last_known_status="starting",
                started_at=_utc_now_iso(),
            )
            self._producers[pid] = entry

        try:
            actual_sid = bridge.start(stream_id=req_sid, max_windows=max_windows)
            with entry.lock:
                entry.bound_stream_id = actual_sid
                entry.last_known_status = "running"
                entry.updated_at = _utc_now_iso()
        except Exception as exc:
            logger.exception("Failed to start replay producer '%s'.", pid)
            with entry.lock:
                entry.bridge.last_error = exc
                entry.last_known_status = "error"
                entry.updated_at = _utc_now_iso()
            raise
        return self._to_response(entry)

    def start_simulation(
        self,
        scenario: str,
        producer_id: Optional[str] = None,
        stream_id: Optional[str] = None,
        seed: int = 42,
        speed: float = 2.0,
        max_windows: Optional[int] = None,
    ) -> dict:
        if scenario not in SCENARIO_CATALOG:
            raise InvalidScenarioError(
                f"Unknown scenario '{scenario}'. Valid scenarios: {sorted(SCENARIO_CATALOG)}"
            )
        spd = _validate_speed(speed)
        pid = producer_id or f"sim-{uuid.uuid4().hex[:8]}"
        req_sid = stream_id or f"synth-{uuid.uuid4().hex[:8]}"

        with self._registry_lock:
            self._evict_if_full_locked()
            if pid in self._producers:
                raise ProducerAlreadyExistsError(f"Producer '{pid}' already exists.")
            self._check_stream_id_conflict_locked(req_sid)
            if self._active_count_locked() >= self._max_active_producers:
                raise ProducerCapacityError(
                    f"Maximum active producer limit ({self._max_active_producers}) reached."
                )
            if len(self._producers) >= self._max_total_producers:
                raise ProducerCapacityError(
                    f"Maximum total producer capacity ({self._max_total_producers}) reached."
                )

            api_client = self._api_client_factory()
            bridge = self._build_sim_bridge(api_client, scenario, int(seed), spd, max_windows)
            entry = ProducerEntry(
                producer_id=pid,
                source_type="synthetic_controlled",
                bridge=bridge,
                api_client=api_client,
                speed=spd,
                scenario_id=scenario,
                seed=int(seed),
                max_windows=max_windows,
                bound_stream_id=req_sid,
                last_known_status="starting",
                started_at=_utc_now_iso(),
            )
            self._producers[pid] = entry

        try:
            actual_sid = bridge.start(stream_id=req_sid)
            with entry.lock:
                entry.bound_stream_id = actual_sid
                entry.last_known_status = "running"
                entry.updated_at = _utc_now_iso()
        except Exception as exc:
            logger.exception("Failed to start simulation producer '%s'.", pid)
            with entry.lock:
                entry.bridge.last_error = exc
                entry.last_known_status = "error"
                entry.updated_at = _utc_now_iso()
            raise
        return self._to_response(entry)

    def list_producers(self) -> list[dict]:
        with self._registry_lock:
            entries = list(self._producers.values())
        return [self._to_response(e) for e in entries]

    def get_producer(self, producer_id: str) -> dict:
        return self._to_response(self._get_entry(producer_id))

    def pause_producer(self, producer_id: str) -> dict:
        entry = self._get_entry(producer_id)
        with entry.lock:
            st = self._compute_producer_status(entry)
            if st != "running":
                raise ProducerStateError(
                    f"Cannot pause producer '{producer_id}' from state '{st}'."
                )
            entry.bridge.pause()
            entry.last_known_status = "paused"
            entry.updated_at = _utc_now_iso()
        return self._to_response(entry)

    def resume_producer(self, producer_id: str) -> dict:
        entry = self._get_entry(producer_id)
        with entry.lock:
            st = self._compute_producer_status(entry)
            if st == "paused":
                entry.bridge.resume()
                entry.last_known_status = "running"
                entry.updated_at = _utc_now_iso()
            elif st == "ready":
                sid = entry.bound_stream_id or f"{entry.source_type}-{uuid.uuid4().hex[:8]}"
                if isinstance(entry.bridge, ReplayBackendBridge):
                    actual_sid = entry.bridge.start(stream_id=sid, max_windows=entry.max_windows)
                else:
                    actual_sid = entry.bridge.start(stream_id=sid)
                entry.bound_stream_id = actual_sid
                entry.started_at = _utc_now_iso()
                entry.last_known_status = "running"
                entry.updated_at = _utc_now_iso()
            else:
                raise ProducerStateError(
                    f"Cannot resume producer '{producer_id}' from state '{st}'."
                )
        return self._to_response(entry)

    def stop_producer(self, producer_id: str) -> dict:
        entry = self._get_entry(producer_id)
        with entry.lock:
            if not entry.explicitly_stopped:
                entry.bridge.stop()
                entry.explicitly_stopped = True
                entry.last_known_status = "stopped"
                entry.updated_at = _utc_now_iso()
                try:
                    entry.api_client.close()
                except Exception:
                    pass
        return self._to_response(entry)

    def reset_producer(self, producer_id: str) -> dict:
        """
        Reset a producer cleanly:
          - If its bound stream is still active: bridge.reset() preserves stream_id.
          - If previously stopped (stream closed & bridge.stream_id is None):
            recreates a fresh bridge with a NEW stream_id without modifying Phase 10.
        """
        entry = self._get_entry(producer_id)
        with entry.lock:
            sid = entry.bridge.stream_id
            stream_status = self._lookup_stream_status(sid)

            if not entry.explicitly_stopped and sid is not None and stream_status == "active":
                entry.bridge.reset()
                entry.bridge._limit_reached_event.clear()
                entry.bridge._stop_event.clear()
                entry.bridge.last_error = None
                entry.last_known_status = "ready"
                entry.updated_at = _utc_now_iso()
            else:
                # Recreate fresh bridge & new stream_id because closed streams cannot be mutated.
                try:
                    entry.api_client.close()
                except Exception:
                    pass
                new_client = self._api_client_factory()
                new_sid = (
                    f"fair-{uuid.uuid4().hex[:8]}"
                    if entry.source_type == "historical_fair"
                    else f"synth-{uuid.uuid4().hex[:8]}"
                )
                if entry.source_type == "historical_fair":
                    new_bridge: BridgeType = self._build_replay_bridge(
                        new_client, entry.speed, entry.max_windows
                    )
                else:
                    new_bridge = self._build_sim_bridge(
                        new_client,
                        entry.scenario_id or "synthetic_3v_nominal",
                        entry.seed if entry.seed is not None else 42,
                        entry.speed,
                        entry.max_windows,
                    )
                entry.api_client = new_client
                entry.bridge = new_bridge
                entry.bound_stream_id = new_sid
                entry.explicitly_stopped = False
                entry.started_at = None
                entry.last_known_status = "ready"
                entry.updated_at = _utc_now_iso()
        return self._to_response(entry)

    def stop_all(self) -> None:
        """Stop all active producers and close clients on FastAPI lifespan shutdown."""
        with self._registry_lock:
            entries = list(self._producers.values())
        for entry in entries:
            try:
                with entry.lock:
                    if not entry.explicitly_stopped:
                        entry.bridge.stop()
                        entry.explicitly_stopped = True
                        entry.last_known_status = "stopped"
                        entry.updated_at = _utc_now_iso()
                    entry.api_client.close()
            except Exception:
                logger.exception("Error stopping producer '%s' during shutdown.", entry.producer_id)
