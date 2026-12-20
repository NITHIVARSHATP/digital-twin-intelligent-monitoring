"""Stage A tests for Phase 12 ProducerManager and orchestration FastAPI router."""

from __future__ import annotations

import threading
import time
from typing import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings
from stream_integration.api_client import BackendApiClient


class _TestClientTransport(httpx.BaseTransport):
    """Thread-safe sync httpx transport delegating to a FastAPI TestClient."""

    def __init__(self, tc: TestClient, lock: threading.Lock) -> None:
        self._tc = tc
        self._lock = lock

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            resp = self._tc.request(
                method=request.method,
                url=str(request.url.raw_path.decode("ascii")),
                headers=dict(request.headers),
                content=request.read(),
            )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
            request=request,
        )


def _make_app_and_client(max_active_producers: int = 4) -> tuple[TestClient, Callable[[], BackendApiClient]]:
    holder: dict[str, TestClient] = {}
    shared_lock = threading.Lock()

    def client_factory() -> BackendApiClient:
        httpx_client = httpx.Client(
            base_url="http://testserver",
            transport=_TestClientTransport(holder["tc"], shared_lock),
        )
        return BackendApiClient(
            base_url="http://testserver",
            client=httpx_client,
            request_deadline_seconds=10.0,
        )

    settings = BackendSettings(max_active_producers=max_active_producers, max_total_producers=16)
    app = create_app(settings=settings, api_client_factory=client_factory)
    tc = TestClient(app)
    holder["tc"] = tc
    return tc, client_factory


def _wait_for_submitted(tc: TestClient, producer_id: str, min_count: int, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        r = tc.get(f"/api/v1/orchestration/producers/{producer_id}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["windows_submitted"] >= min_count:
            return last
        time.sleep(0.05)
    raise AssertionError(
        f"Producer '{producer_id}' submitted only {last.get('windows_submitted')} < {min_count}: {last}"
    )


def test_scenarios_and_replay_catalog() -> None:
    tc, _ = _make_app_and_client()
    with tc:
        r_scen = tc.get("/api/v1/orchestration/scenarios")
        assert r_scen.status_code == 200
        scenarios = r_scen.json()
        assert len(scenarios) == 6
        ids = {s["scenario_id"] for s in scenarios}
        assert "synthetic_3v_nominal" in ids
        assert "synthetic_3v_vibration_ramp" in ids
        assert all(s["data_mode"] == "synthetic_controlled" for s in scenarios)

        r_cat = tc.get("/api/v1/orchestration/replay/catalog")
        assert r_cat.status_code == 200
        cat = r_cat.json()
        assert cat["total_recordings"] == 377
        assert cat["total_windows"] == 7540
        assert len(cat["phases"]) == 4


def test_validation_rejects_unknown_scenario_and_invalid_speed() -> None:
    tc, _ = _make_app_and_client()
    with tc:
        r_bad_scen = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={"scenario": "not_a_real_scenario", "speed": 2.0},
        )
        assert r_bad_scen.status_code == 422

        r_slow = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={"scenario": "synthetic_3v_nominal", "speed": 0.1},
        )
        assert r_slow.status_code == 422

        r_fast = tc.post(
            "/api/v1/orchestration/replay/start",
            json={"speed": 50.0},
        )
        assert r_fast.status_code == 422


def test_replay_lifecycle_pause_resume_reset_stop_and_recreate() -> None:
    tc, _ = _make_app_and_client()
    with tc:
        r_start = tc.post(
            "/api/v1/orchestration/replay/start",
            json={
                "producer_id": "rep-life",
                "stream_id": "fair-life",
                "speed": 20.0,
                "max_windows": 20,
            },
        )
        assert r_start.status_code == 201, r_start.text
        body = r_start.json()
        assert body["source_type"] == "historical_fair"
        assert body["stream_id"] == "fair-life"

        st = _wait_for_submitted(tc, "rep-life", 2)
        if st["producer_status"] == "running":
            r_pause = tc.post("/api/v1/orchestration/producers/rep-life/pause")
            assert r_pause.status_code == 200
            assert r_pause.json()["producer_status"] == "paused"

            r_res = tc.post("/api/v1/orchestration/producers/rep-life/resume")
            assert r_res.status_code == 200
            assert r_res.json()["producer_status"] == "running"

        # Wait for completion or at least 10 windows, then reset while stream is still active
        _wait_for_submitted(tc, "rep-life", 10)
        r_reset_active = tc.post("/api/v1/orchestration/producers/rep-life/reset")
        assert r_reset_active.status_code == 200, r_reset_active.text
        ra = r_reset_active.json()
        assert ra["producer_status"] == "ready"
        assert ra["stream_id"] == "fair-life"
        assert ra["stream_status"] == "active"
        assert ra["windows_submitted"] == 0

        # Stop closes bound stream
        r_stop = tc.post("/api/v1/orchestration/producers/rep-life/stop")
        assert r_stop.status_code == 200, r_stop.text
        assert r_stop.json()["producer_status"] == "stopped"

        # Old stream must now be closed
        r_old_stream = tc.get("/api/v1/streams/fair-life")
        assert r_old_stream.status_code == 200
        assert r_old_stream.json()["status"] == "closed"

        # Reset after stop must recreate a fresh bridge with a NEW stream_id
        r_reset_stopped = tc.post("/api/v1/orchestration/producers/rep-life/reset")
        assert r_reset_stopped.status_code == 200, r_reset_stopped.text
        rs = r_reset_stopped.json()
        assert rs["producer_status"] == "ready"
        assert rs["stream_id"] != "fair-life"

        # Resuming ready recreated producer starts streaming into the new stream_id
        r_restart = tc.post("/api/v1/orchestration/producers/rep-life/resume")
        assert r_restart.status_code == 200
        _wait_for_submitted(tc, "rep-life", 2)


def test_simulation_concurrent_isolation_duplicates_and_capacity() -> None:
    tc, _ = _make_app_and_client(max_active_producers=2)
    with tc:
        r1 = tc.post(
            "/api/v1/orchestration/replay/start",
            json={"producer_id": "p1", "stream_id": "s1", "speed": 5.0, "max_windows": 50},
        )
        assert r1.status_code == 201

        # Duplicate producer_id -> 409
        r_dup_p = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={"producer_id": "p1", "scenario": "synthetic_3v_nominal", "speed": 5.0},
        )
        assert r_dup_p.status_code == 409

        # Duplicate active stream_id -> 409
        r_dup_s = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={"producer_id": "p2", "stream_id": "s1", "scenario": "synthetic_3v_nominal", "speed": 5.0},
        )
        assert r_dup_s.status_code == 409

        r2 = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={
                "producer_id": "p2",
                "stream_id": "s2",
                "scenario": "synthetic_3v_vibration_ramp",
                "seed": 42,
                "speed": 5.0,
                "max_windows": 50,
            },
        )
        assert r2.status_code == 201

        # 3rd active producer exceeds max_active_producers=2 -> 429
        r3 = tc.post(
            "/api/v1/orchestration/simulation/start",
            json={"producer_id": "p3", "scenario": "synthetic_5v_nominal", "speed": 5.0},
        )
        assert r3.status_code == 429

        _wait_for_submitted(tc, "p1", 3)
        _wait_for_submitted(tc, "p2", 3)

        s1 = tc.get("/api/v1/streams/s1/status").json()["assessment"]
        s2 = tc.get("/api/v1/streams/s2/status").json()["assessment"]
        assert s1["data_mode"] == "historical_fair"
        assert s2["data_mode"] == "synthetic_controlled"
        assert s2["scenario_id"] == "synthetic_3v_vibration_ramp"
        assert s1["telemetry"] is not None and len(s1["telemetry"]) == 13
        assert s2["telemetry"] is not None and len(s2["telemetry"]) == 13

        # Trigger stop_all() explicitly while the ASGI portal is alive (avoids
        # Starlette TestClient lifespan deadlock when a background thread is mid-request).
        tc.app.state.producer_manager.stop_all()

        p1_final = tc.app.state.producer_manager.get_producer("p1")
        p2_final = tc.app.state.producer_manager.get_producer("p2")
        assert p1_final["producer_status"] == "stopped", p1_final
        assert p2_final["producer_status"] == "stopped", p2_final
        assert tc.get("/api/v1/streams/s1").json()["status"] == "closed"
        assert tc.get("/api/v1/streams/s2").json()["status"] == "closed"


def test_missing_producer_returns_404() -> None:
    tc, _ = _make_app_and_client()
    with tc:
        assert tc.get("/api/v1/orchestration/producers/nonexistent").status_code == 404
        assert tc.post("/api/v1/orchestration/producers/nonexistent/pause").status_code == 404
        assert tc.post("/api/v1/orchestration/producers/nonexistent/stop").status_code == 404
        assert tc.post("/api/v1/orchestration/producers/nonexistent/reset").status_code == 404
