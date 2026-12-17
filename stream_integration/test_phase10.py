"""Phase 10 Automated Test Suite: Historical Replay & Controlled Simulation Integration."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings
from controlled_simulation import ControlledFaultSimulator, SCENARIO_CATALOG
from controlled_simulation.scenarios import BAND_POWER_FEATURES, NYQUIST_HZ
from stream_integration import BackendApiClient, BackendApiError, ReplayBackendBridge, SimulationBackendBridge


@pytest.fixture()
def backend_client():
    app = create_app()
    with TestClient(app) as tc:
        api = BackendApiClient(client=tc, request_deadline_seconds=6.0)
        yield tc, api


def test_historical_replay_chronological_and_feature_preservation(backend_client) -> None:
    tc, api = backend_client
    bridge = ReplayBackendBridge(api_client=api, speed=500.0, max_windows=15)
    # Limit to first 20 rows for fast deterministic test
    bridge.engine._data = bridge.engine._data.head(20).reset_index(drop=True)

    sid = bridge.start(stream_id="hist_test_1")
    assert bridge.wait_until_finished(timeout=15.0)
    assert bridge.last_error is None
    assert bridge.submitted_count == 15

    hist = api.get_history(sid, limit=50)
    assert hist["count"] == 15
    items = hist["items"]
    timestamps = [it["event_timestamp"] for it in items]
    assert timestamps == sorted(timestamps)
    assert all(it["data_mode"] == "historical_fair" for it in items)
    assert [it["window_index"] for it in items] == list(range(15))

    bridge.stop()
    assert bridge.stream_id is None
    assert tc.get(f"/api/v1/streams/{sid}").json()["status"] == "closed"


def test_replay_pause_resume_reset_and_stop_lifecycle(backend_client) -> None:
    tc, api = backend_client
    bridge = ReplayBackendBridge(api_client=api, speed=0.5, max_windows=20)
    bridge.engine._data = bridge.engine._data.head(20).reset_index(drop=True)

    sid1 = bridge.start(stream_id="hist_ctrl")
    deadline = time.time() + 5.0
    while bridge.submitted_count < 2 and time.time() < deadline:
        time.sleep(0.02)

    bridge.pause()
    paused_cnt = bridge.submitted_count
    time.sleep(0.25)
    assert bridge.submitted_count == paused_cnt

    bridge.resume()
    deadline = time.time() + 5.0
    while bridge.submitted_count <= paused_cnt and time.time() < deadline:
        time.sleep(0.02)
    assert bridge.submitted_count > paused_cnt

    # Reset preserves stream_id and clears backend history
    bridge.reset()
    assert bridge.stream_id == sid1
    assert api.get_history(sid1)["count"] == 0
    assert tc.get(f"/api/v1/streams/{sid1}").json()["windows_processed"] == 0

    # Stop closes backend stream and clears stream_id so next start creates a new stream
    bridge.stop()
    assert bridge.stream_id is None
    assert tc.get(f"/api/v1/streams/{sid1}").json()["status"] == "closed"

    bridge.set_speed(500.0)
    sid2 = bridge.start()
    assert sid2 != sid1
    bridge.stop()


def test_controlled_simulation_reproducibility_and_bounds() -> None:
    for scenario in SCENARIO_CATALOG:
        sim_a = ControlledFaultSimulator(scenario=scenario, seed=123, max_windows=10)
        sim_b = ControlledFaultSimulator(scenario=scenario, seed=123, max_windows=10)
        seq_a = [sim_a.generate_step(k) for k in range(10)]
        seq_b = [sim_b.generate_step(k) for k in range(10)]
        assert seq_a == seq_b

        for w in seq_a:
            assert w["data_mode"] == "synthetic_controlled"
            assert w["vibration_rms"] >= 0.01
            assert w["vibration_peak_abs"] >= w["vibration_rms"]
            assert w["vibration_crest_factor"] >= 1.0
            assert 0.0 <= w["vibration_dominant_frequency_hz"] <= NYQUIST_HZ
            for bp in BAND_POWER_FEATURES:
                assert w[bp] >= 0.0


def test_controlled_simulation_scenarios_via_backend(backend_client) -> None:
    _, api = backend_client

    # 1. Transient impulse should NOT trigger persistent alert
    sim_tr = SimulationBackendBridge(api, scenario="synthetic_3v_transient_impulse", speed=200.0, seed=42, max_windows=10)
    sid_tr = sim_tr.start(stream_id="sim_transient")
    assert sim_tr.wait_until_finished(timeout=10.0)
    assert sim_tr.last_error is None
    st_tr = api.get_status(sid_tr)["assessment"]
    assert st_tr["persistence"]["alert_active"] is False
    sim_tr.stop()

    # 2. Gradual 3V ramp triggers actionable 3V persistence deviation
    sim_ramp = SimulationBackendBridge(api, scenario="synthetic_3v_vibration_ramp", speed=200.0, seed=42, max_windows=12)
    sid_ramp = sim_ramp.start(stream_id="sim_ramp")
    assert sim_ramp.wait_until_finished(timeout=10.0)
    st_ramp = api.get_status(sid_ramp)["assessment"]
    assert st_ramp["persistence"]["alert_active"] is True
    assert st_ramp["alert_interpretation"] == "PERSISTENT_3V_BASELINE_DEVIATION"
    assert st_ramp["actionable_escalation"] is True
    sim_ramp.stop()

    # 3. 5V nominal triggers non-escalating 5V regime interpretation
    sim_5v = SimulationBackendBridge(api, scenario="synthetic_5v_nominal", speed=200.0, seed=42, max_windows=6)
    sid_5v = sim_5v.start(stream_id="sim_5v")
    assert sim_5v.wait_until_finished(timeout=10.0)
    st_5v = api.get_status(sid_5v)["assessment"]
    assert st_5v["alert_interpretation"] == "PERSISTENT_DEVIATION_UNDER_5V_REGIME"
    assert st_5v["actionable_escalation"] is False
    sim_5v.stop()

    # 4. Low-power dropout triggers LOW_OR_ZERO_POWER
    sim_lp = SimulationBackendBridge(api, scenario="synthetic_low_power_dropout", speed=200.0, seed=42, max_windows=6)
    sid_lp = sim_lp.start(stream_id="sim_lp")
    assert sim_lp.wait_until_finished(timeout=10.0)
    st_lp = api.get_status(sid_lp)["assessment"]
    assert st_lp["operating_regime"]["regime"] == "LOW_OR_ZERO_POWER"
    sim_lp.stop()


def test_concurrent_historical_and_synthetic_streams_isolation(backend_client) -> None:
    _, api = backend_client
    replay_bridge = ReplayBackendBridge(api, speed=500.0, max_windows=10)
    replay_bridge.engine._data = replay_bridge.engine._data.head(10).reset_index(drop=True)
    sim_bridge = SimulationBackendBridge(api, scenario="synthetic_3v_vibration_ramp", speed=200.0, seed=7, max_windows=10)

    sid_hist = replay_bridge.start(stream_id="conc_hist")
    sid_sim = sim_bridge.start(stream_id="conc_sim")
    assert sid_hist != sid_sim

    assert replay_bridge.wait_until_finished(timeout=15.0)
    assert sim_bridge.wait_until_finished(timeout=15.0)
    assert replay_bridge.last_error is None
    assert sim_bridge.last_error is None

    h_hist = api.get_history(sid_hist)["items"]
    h_sim = api.get_history(sid_sim)["items"]
    assert len(h_hist) == 10 and all(x["data_mode"] == "historical_fair" for x in h_hist)
    assert len(h_sim) == 10 and all(x["data_mode"] == "synthetic_controlled" for x in h_sim)

    # Historical 01-Start 3V stays non-escalated while synthetic ramp escalates
    assert h_hist[-1]["persistence"]["alert_active"] is False
    assert h_sim[-1]["persistence"]["alert_active"] is True

    replay_bridge.stop()
    sim_bridge.stop()


def test_error_handling_409_429_and_hard_deadline_shutdown() -> None:
    # 1. Test 429 capacity error on create_stream
    settings = BackendSettings(max_active_sessions=1, max_total_sessions=4)
    app = create_app(settings)
    with TestClient(app) as tc:
        api = BackendApiClient(client=tc, request_deadline_seconds=5.0)
        sim1 = SimulationBackendBridge(api, scenario="synthetic_3v_nominal", speed=10.0, max_windows=5)
        sim2 = SimulationBackendBridge(api, scenario="synthetic_3v_nominal", speed=10.0, max_windows=5)
        sid1 = sim1.start(stream_id="cap_1")
        with pytest.raises(BackendApiError) as exc_info:
            sim2.start(stream_id="cap_2")
        assert exc_info.value.status_code == 429
        sim1.stop()

        # 2. Test 409 Conflict mid-stream stops bridge cleanly
        sim3 = SimulationBackendBridge(api, scenario="synthetic_3v_nominal", speed=5.0, max_windows=30)
        sid3 = sim3.start(stream_id="mid_close")
        time.sleep(0.15)
        api.close_stream(sid3)
        deadline = time.time() + 5.0
        while sim3.last_error is None and time.time() < deadline:
            time.sleep(0.05)
        assert isinstance(sim3.last_error, BackendApiError)
        assert sim3.last_error.status_code == 409
        sim3.stop()

    # 3. Test hard overall request deadline forces clean thread termination
    class SlowMockClient:
        def post(self, *args: Any, **kwargs: Any) -> httpx.Response:
            if len(args) > 0 and args[0] == "/api/v1/streams":
                return httpx.Response(201, json={"stream_id": "slow_s"})
            time.sleep(1.5)
            return httpx.Response(200, json={})

        def get(self, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(200, json={})

    slow_api = BackendApiClient(client=SlowMockClient(), request_deadline_seconds=0.2)  # type: ignore[arg-type]
    sim_slow = SimulationBackendBridge(slow_api, scenario="synthetic_3v_nominal", speed=50.0, max_windows=5)
    sim_slow.start(stream_id="slow_s")
    deadline = time.time() + 3.0
    while sim_slow.last_error is None and time.time() < deadline:
        time.sleep(0.05)
    assert isinstance(sim_slow.last_error, BackendApiError)
    assert "hard deadline" in str(sim_slow.last_error)
    sim_slow.stop()
    assert sim_slow.simulator._thread is None
    assert sim_slow._consumer_thread is None
