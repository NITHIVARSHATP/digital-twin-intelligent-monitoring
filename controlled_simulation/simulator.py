"""
Thread-safe, reproducible ControlledFaultSimulator for Phase 10.

Emits 100 ms feature windows matching the Phase 9 WindowInput schema with
data_mode = "synthetic_controlled". Uses interruptible Event.wait() timing
and enforces thread termination verification on stop().
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from controlled_simulation.scenarios import (
    ALL_FEATURES,
    BAND_POWER_FEATURES,
    DEFAULT_TRAIN_CSV,
    SCENARIO_CATALOG,
    DatasetDerivedBaselines,
    enforce_window_validity,
    load_dataset_baselines,
)


DEFAULT_BASE_TIMESTAMP = "2020-12-02T18:05:00+00:00"
WINDOW_STEP_SECONDS = 0.10


class ControlledFaultSimulator:
    """Reproducible synthetic deviation generator with start/pause/resume/stop/speed controls."""

    def __init__(
        self,
        scenario: str = "synthetic_3v_nominal",
        on_record: Optional[Callable[[dict], None]] = None,
        speed: float = 10.0,
        seed: int = 42,
        max_windows: Optional[int] = None,
        base_timestamp: str = DEFAULT_BASE_TIMESTAMP,
        train_csv_path: Path | str = DEFAULT_TRAIN_CSV,
    ) -> None:
        if scenario not in SCENARIO_CATALOG:
            raise ValueError(f"Unknown scenario '{scenario}'. Valid: {sorted(SCENARIO_CATALOG)}")
        self._validate_speed(speed)
        if max_windows is not None and max_windows <= 0:
            raise ValueError("max_windows must be positive when provided.")

        self.scenario = scenario
        self.on_record = on_record or (lambda rec: None)
        self._speed = float(speed)
        self.seed = int(seed)
        self.max_windows = max_windows
        self.base_dt = datetime.fromisoformat(base_timestamp)
        if self.base_dt.tzinfo is None:
            self.base_dt = self.base_dt.replace(tzinfo=timezone.utc)

        self.baselines: DatasetDerivedBaselines = load_dataset_baselines(train_csv_path)
        self._rng = np.random.default_rng(self.seed)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._thread: Optional[threading.Thread] = None
        self._state = "ready"
        self._step_index = 0
        self._error: Optional[BaseException] = None

    @staticmethod
    def _validate_speed(speed: float) -> None:
        if speed <= 0:
            raise ValueError("Simulation speed multiplier must be > 0.")

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def speed(self) -> float:
        with self._lock:
            return self._speed

    @property
    def current_step(self) -> int:
        with self._lock:
            return self._step_index

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def set_speed(self, speed: float) -> None:
        self._validate_speed(speed)
        with self._lock:
            self._speed = float(speed)

    def generate_step(self, step_k: int) -> dict:
        """Generate one deterministic window dict for step_k using the seeded RNG."""
        b = self.baselines
        # Choose base reference medians/scales
        use_5v = self.scenario == "synthetic_5v_nominal"
        med = b.medians_5v if use_5v else b.medians_3v
        sc = b.scales_5v if use_5v else b.scales_3v

        raw: dict[str, float] = {}
        for feat in ALL_FEATURES:
            noise = float(self._rng.normal(loc=0.0, scale=0.25 * sc[feat]))
            raw[feat] = med[feat] + noise

        if self.scenario == "synthetic_3v_vibration_ramp":
            # Progressive controlled deviation starting at step 4
            ramp = max(0.0, (step_k - 3) * 0.35)
            raw["vibration_rms"] += ramp
            raw["vibration_peak_abs"] += ramp * 4.5
            raw["vibration_band_power_0_4000_hz"] += ramp * 2.0
        elif self.scenario == "synthetic_3v_transient_impulse":
            # Brief 2-window impulse at steps 4 and 5
            if step_k in (4, 5):
                raw["vibration_peak_abs"] *= 3.5
                raw["vibration_rms"] *= 1.6
        elif self.scenario == "synthetic_3v_to_5v_step":
            if 4 <= step_k <= 5:
                # Intermediate transition voltage -> UNKNOWN_OR_TRANSITION_REGIME
                for feat in ALL_FEATURES:
                    raw[feat] = 0.5 * (b.medians_3v[feat] + b.medians_5v[feat]) + float(
                        self._rng.normal(0.0, 0.15 * b.scales_3v[feat])
                    )
                raw["Voltage"] = 3.95
            elif step_k >= 6:
                for feat in ALL_FEATURES:
                    raw[feat] = b.medians_5v[feat] + float(
                        self._rng.normal(0.0, 0.25 * b.scales_5v[feat])
                    )
        elif self.scenario == "synthetic_low_power_dropout":
            if step_k >= 3:
                raw["Voltage"] = 0.05
                raw["Current"] = 0.01
                raw["speed_rpm"] = 0.0
                raw["vibration_rms"] = 0.05
                raw["vibration_peak_abs"] = 0.15
                for bp in BAND_POWER_FEATURES:
                    raw[bp] = 0.001

        valid = enforce_window_validity(raw, b.bounds)
        event_ts = (self.base_dt + timedelta(seconds=WINDOW_STEP_SECONDS * step_k)).isoformat()

        return {
            "data_mode": "synthetic_controlled",
            "scenario_id": self.scenario,
            "scenario_description": SCENARIO_CATALOG[self.scenario]["description"],
            "simulation_step": step_k,
            "phase": None,
            "recording": f"SYNTH_{self.scenario}_seed{self.seed}",
            "window_index": step_k,
            "event_timestamp": event_ts,
            **valid,
        }

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Simulator is already running.")
            if self._state == "completed":
                raise RuntimeError("Simulation completed. Call stop() to reset.")
            self._stop_event.clear()
            self._resume_event.set()
            self._error = None
            self._state = "running"
            self._thread = threading.Thread(
                target=self._run,
                name=f"FAIR-Controlled-Sim-{self.scenario}",
                daemon=True,
            )
            self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if self._state == "running":
                self._resume_event.clear()
                self._state = "paused"

    def resume(self) -> None:
        with self._lock:
            if self._state == "paused":
                self._state = "running"
                self._resume_event.set()

    def stop(self, reset: bool = True, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._resume_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise RuntimeError("ControlledFaultSimulator thread failed to terminate cleanly.")

        with self._lock:
            self._thread = None
            if reset:
                self._step_index = 0
                self._rng = np.random.default_rng(self.seed)
                self._state = "ready"
            else:
                self._state = "stopped"

    def wait_until_finished(self, timeout: Optional[float] = None) -> bool:
        thread = self._thread
        if thread:
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return self.state == "completed"

    def _run(self) -> None:
        try:
            while self.max_windows is None or self._step_index < self.max_windows:
                if self._stop_event.is_set():
                    break

                # Interruptible pause wait
                while not self._resume_event.is_set():
                    if self._stop_event.is_set():
                        return
                    self._resume_event.wait(timeout=0.05)

                if self._stop_event.is_set():
                    break

                if self._step_index > 0:
                    with self._lock:
                        spd = self._speed
                    # Interruptible timing wait
                    if self._stop_event.wait(timeout=WINDOW_STEP_SECONDS / spd):
                        break

                payload = self.generate_step(self._step_index)
                self.on_record(payload)

                with self._lock:
                    self._step_index += 1

            with self._lock:
                if self._stop_event.is_set():
                    self._state = "stopped"
                else:
                    self._state = "completed"
        except BaseException as exc:
            self._error = exc
            with self._lock:
                self._state = "error"
