"""
Phase 10 Stream Bridges connecting HistoricalReplayEngine and ControlledFaultSimulator
to the Phase 9 FastAPI backend without modifying Phase 5-9 code.

Thread coordination & shutdown guarantees:
  - Bounded queue.Queue(maxsize=64) decouples producer timing from HTTP I/O.
  - Sentinel-free shutdown: consumer polls queue.get(timeout=0.05) checking _stop_event.
  - Producer puts with timeout=0.05 checking _stop_event, so a full queue never blocks stop().
  - On stop() or API error/timeout, remaining queued items are discarded and both threads
    are joined and verified with is_alive() == False.
  - stop() always closes the backend stream and clears stream_id to prevent duplicate
    re-submission into retained backend history.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Optional

from controlled_simulation import ControlledFaultSimulator
from historical_replay.replay_engine import DEFAULT_DATASET, HistoricalReplayEngine
from stream_integration.api_client import BackendApiClient, BackendApiError


class _BaseBackendBridge:
    """Shared bounded-queue producer/consumer bridge logic."""

    def __init__(
        self,
        api_client: BackendApiClient,
        data_mode: str,
        worker_name: str,
        queue_maxsize: int = 64,
    ) -> None:
        self._api = api_client
        self._data_mode = data_mode
        self._worker_name = worker_name
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=queue_maxsize)
        self._stop_event = threading.Event()
        self._limit_reached_event = threading.Event()
        self._lock = threading.RLock()
        self._consumer_thread: Optional[threading.Thread] = None

        self.stream_id: Optional[str] = None
        self.submitted_count = 0
        self.enqueued_count = 0
        self.latest_response: Optional[dict[str, Any]] = None
        self.last_error: Optional[BaseException] = None
        self._max_windows: Optional[int] = None

    def _enqueue_record(self, payload: dict[str, Any]) -> None:
        """Non-blocking-safe enqueue from producer thread."""
        with self._lock:
            if self._max_windows is not None and self.enqueued_count >= self._max_windows:
                self._limit_reached_event.set()
                return

        while not self._stop_event.is_set() and not self._limit_reached_event.is_set():
            try:
                self._queue.put(payload, timeout=0.05)
                with self._lock:
                    self.enqueued_count += 1
                    if self._max_windows is not None and self.enqueued_count >= self._max_windows:
                        self._limit_reached_event.set()
                return
            except queue.Full:
                continue

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _consume_loop(self, producer_stop_fn: Any) -> None:
        """Sequential HTTP consumer; halts immediately on any API error or timeout."""
        try:
            while not self._stop_event.is_set():
                try:
                    payload = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._is_producer_done():
                        break
                    continue

                if self._stop_event.is_set():
                    break

                sid = self.stream_id
                if sid is None:
                    break

                resp = self._api.assess_window(sid, payload)
                with self._lock:
                    self.submitted_count += 1
                    self.latest_response = resp
        except BaseException as exc:
            with self._lock:
                self.last_error = exc
            self._stop_event.set()
            try:
                producer_stop_fn()
            except Exception:
                pass
            self._drain_queue()

    def _is_producer_done(self) -> bool:
        raise NotImplementedError

    def _start_consumer(self, producer_stop_fn: Any) -> None:
        self._consumer_thread = threading.Thread(
            target=self._consume_loop,
            args=(producer_stop_fn,),
            name=self._worker_name,
            daemon=True,
        )
        self._consumer_thread.start()

    def _join_consumer(self) -> None:
        t = self._consumer_thread
        if t and t.is_alive() and t is not threading.current_thread():
            timeout = self._api.request_deadline_seconds + 2.0
            t.join(timeout=timeout)
            if t.is_alive():
                err = RuntimeError(f"Consumer thread '{self._worker_name}' did not terminate cleanly.")
                self.last_error = err
                raise err
        self._consumer_thread = None

    def _ensure_stream(self, requested_stream_id: Optional[str] = None) -> str:
        if self.stream_id is None:
            meta = self._api.create_stream(stream_id=requested_stream_id, data_mode=self._data_mode)
            self.stream_id = str(meta["stream_id"])
        return self.stream_id

    def _close_bound_stream(self) -> None:
        sid = self.stream_id
        if sid is not None:
            try:
                self._api.close_stream(sid)
            except BackendApiError:
                pass
            finally:
                self.stream_id = None


class ReplayBackendBridge(_BaseBackendBridge):
    """Connects unmodified HistoricalReplayEngine to Phase 9 backend HTTP API."""

    def __init__(
        self,
        api_client: BackendApiClient,
        csv_path: Path | str = DEFAULT_DATASET,
        speed: float = 10.0,
        max_windows: Optional[int] = None,
    ) -> None:
        super().__init__(
            api_client=api_client,
            data_mode="historical_fair",
            worker_name="FAIR-Replay-HTTP-Worker",
        )
        self._engine = HistoricalReplayEngine(
            csv_path=csv_path,
            on_record=self._enqueue_record,
            speed=speed,
        )
        self._max_windows = max_windows

    @property
    def engine(self) -> HistoricalReplayEngine:
        return self._engine

    def _is_producer_done(self) -> bool:
        return (
            self._limit_reached_event.is_set()
            or self._engine.state in {"completed", "stopped", "error", "ready"}
        ) and self._queue.empty()

    def start(self, stream_id: Optional[str] = None, max_windows: Optional[int] = None) -> str:
        if max_windows is not None:
            self._max_windows = max_windows
        with self._lock:
            self._stop_event.clear()
            self._limit_reached_event.clear()
            self.last_error = None
            sid = self._ensure_stream(stream_id)
            self._start_consumer(lambda: self._engine.stop(reset=False))
            self._engine.start()
            return sid

    def pause(self) -> None:
        self._engine.pause()

    def resume(self) -> None:
        self._engine.resume()

    def set_speed(self, speed: float) -> None:
        self._engine.set_speed(speed)

    def wait_until_finished(self, timeout: Optional[float] = 30.0) -> bool:
        if self._limit_reached_event.wait(timeout=timeout):
            self._engine.stop(reset=False)
        else:
            self._engine.wait_until_finished(timeout=timeout)
        t = self._consumer_thread
        if t and t.is_alive():
            t.join(timeout=timeout or (self._api.request_deadline_seconds + 2.0))
            if t.is_alive():
                return False
        return True

    def reset(self) -> None:
        """Stop threads if active, reset backend stream (keeping stream_id), reset cursor."""
        self._stop_threads_only(reset_producer=True)
        if self.stream_id is not None:
            self._api.reset_stream(self.stream_id)

    def stop(self) -> None:
        """Halt threads, verify termination, and close backend stream to prevent duplicates."""
        self._stop_threads_only(reset_producer=True)
        self._close_bound_stream()

    def close(self) -> None:
        self.stop()

    def _stop_threads_only(self, reset_producer: bool = True) -> None:
        self._stop_event.set()
        self._engine.stop(reset=reset_producer)
        if self._engine._thread is not None and self._engine._thread.is_alive():
            raise RuntimeError("HistoricalReplayEngine thread remained alive after stop().")
        self._drain_queue()
        self._join_consumer()
        with self._lock:
            self.enqueued_count = 0
            if reset_producer:
                self.submitted_count = 0
                self.latest_response = None


class SimulationBackendBridge(_BaseBackendBridge):
    """Connects ControlledFaultSimulator to Phase 9 backend HTTP API."""

    def __init__(
        self,
        api_client: BackendApiClient,
        scenario: str = "synthetic_3v_nominal",
        speed: float = 10.0,
        seed: int = 42,
        max_windows: Optional[int] = None,
    ) -> None:
        super().__init__(
            api_client=api_client,
            data_mode="synthetic_controlled",
            worker_name="FAIR-Sim-HTTP-Worker",
        )
        self._simulator = ControlledFaultSimulator(
            scenario=scenario,
            on_record=self._enqueue_record,
            speed=speed,
            seed=seed,
            max_windows=max_windows,
        )
        self._max_windows = max_windows

    @property
    def simulator(self) -> ControlledFaultSimulator:
        return self._simulator

    def _is_producer_done(self) -> bool:
        return (
            self._limit_reached_event.is_set()
            or self._simulator.state in {"completed", "stopped", "error", "ready"}
        ) and self._queue.empty()

    def start(self, stream_id: Optional[str] = None) -> str:
        with self._lock:
            self._stop_event.clear()
            self._limit_reached_event.clear()
            self.last_error = None
            sid = self._ensure_stream(stream_id)
            self._start_consumer(lambda: self._simulator.stop(reset=False))
            self._simulator.start()
            return sid

    def pause(self) -> None:
        self._simulator.pause()

    def resume(self) -> None:
        self._simulator.resume()

    def set_speed(self, speed: float) -> None:
        self._simulator.set_speed(speed)

    def wait_until_finished(self, timeout: Optional[float] = 30.0) -> bool:
        ok_prod = self._simulator.wait_until_finished(timeout=timeout)
        t = self._consumer_thread
        if t and t.is_alive():
            t.join(timeout=timeout or (self._api.request_deadline_seconds + 2.0))
            if t.is_alive():
                return False
        return ok_prod

    def reset(self) -> None:
        """Stop threads if active, reset backend stream (keeping stream_id), reset simulator."""
        self._stop_threads_only(reset_producer=True)
        if self.stream_id is not None:
            self._api.reset_stream(self.stream_id)

    def stop(self) -> None:
        """Halt threads, verify termination, and close backend stream."""
        self._stop_threads_only(reset_producer=True)
        self._close_bound_stream()

    def close(self) -> None:
        self.stop()

    def _stop_threads_only(self, reset_producer: bool = True) -> None:
        self._stop_event.set()
        self._simulator.stop(reset=reset_producer)
        self._drain_queue()
        self._join_consumer()
        with self._lock:
            self.enqueued_count = 0
            if reset_producer:
                self.submitted_count = 0
                self.latest_response = None
