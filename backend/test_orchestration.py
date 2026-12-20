"""End-to-end orchestration route tests using the existing FastAPI test client."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from stream_integration import BackendApiClient


@pytest.fixture()
def orchestration_client():
    client_ref: dict[str, TestClient] = {}
    app = create_app(api_client_factory=lambda: BackendApiClient(client=client_ref["client"]))
    with TestClient(app) as client:
        client_ref["client"] = client
        yield client


def test_scenario_and_replay_catalog_routes(orchestration_client: TestClient) -> None:
    scenarios = orchestration_client.get("/api/v1/orchestration/scenarios")
    assert scenarios.status_code == 200
    scenario_ids = {item["scenario_id"] for item in scenarios.json()}
    assert scenario_ids == {
        "synthetic_3v_nominal",
        "synthetic_5v_nominal",
        "synthetic_3v_vibration_ramp",
        "synthetic_3v_transient_impulse",
        "synthetic_3v_to_5v_step",
        "synthetic_low_power_dropout",
    }

    catalog_response = orchestration_client.get("/api/v1/orchestration/replay/catalog")
    assert catalog_response.status_code == 200
    catalog = catalog_response.json()
    assert catalog["dataset_name"] == Path("FAIR_preprocessed_all.csv").name
    assert catalog["total_recordings"] == 377
    assert catalog["total_windows"] == 7540
    assert catalog["window_duration_ms"] == 100
    assert len(catalog["phases"]) == 4
    assert "not raw" in catalog["note"].lower()


@pytest.mark.parametrize(
    ("source", "start_path", "body", "expected_mode"),
    [
        (
            "simulation",
            "/api/v1/orchestration/simulation/start",
            {"scenario": "synthetic_3v_nominal", "producer_id": "e3-sim", "stream_id": "e3-sim-stream", "speed": 0.5, "max_windows": 5000},
            "synthetic_controlled",
        ),
        (
            "replay",
            "/api/v1/orchestration/replay/start",
            {"producer_id": "e3-replay", "stream_id": "e3-fair-stream", "speed": 0.5, "max_windows": 7540},
            "historical_fair",
        ),
    ],
)
def test_producer_route_lifecycle_and_stream_identity(
    orchestration_client: TestClient,
    source: str,
    start_path: str,
    body: dict,
    expected_mode: str,
) -> None:
    started_response = orchestration_client.post(start_path, json=body)
    assert started_response.status_code == 201
    started = started_response.json()
    producer_id = started["producer_id"]
    original_stream_id = started["stream_id"]
    assert started["source_type"] == expected_mode
    assert started["producer_status"] in {"starting", "running"}
    assert started["stream_status"] == "active"

    stream = orchestration_client.get(f"/api/v1/streams/{original_stream_id}")
    assert stream.status_code == 200
    assert stream.json()["stream_id"] == original_stream_id
    assert stream.json()["data_mode"] == expected_mode

    listed = orchestration_client.get("/api/v1/orchestration/producers")
    assert listed.status_code == 200
    assert any(item["producer_id"] == producer_id and item["stream_id"] == original_stream_id for item in listed.json())
    detail = orchestration_client.get(f"/api/v1/orchestration/producers/{producer_id}")
    assert detail.status_code == 200
    assert detail.json()["stream_id"] == original_stream_id

    duplicate = orchestration_client.post(start_path, json=body)
    assert duplicate.status_code == 409

    paused_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/pause")
    assert paused_response.status_code == 200
    assert paused_response.json()["producer_status"] == "paused"
    assert paused_response.json()["stream_status"] == "active"

    resumed_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/resume")
    assert resumed_response.status_code == 200
    assert resumed_response.json()["producer_status"] == "running"
    assert resumed_response.json()["stream_id"] == original_stream_id

    active_reset_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/reset")
    assert active_reset_response.status_code == 200
    active_reset = active_reset_response.json()
    assert active_reset["producer_status"] == "ready"
    assert active_reset["stream_id"] == original_stream_id
    assert active_reset["stream_status"] == "active"

    restarted_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/resume")
    assert restarted_response.status_code == 200
    assert restarted_response.json()["producer_status"] == "running"
    assert restarted_response.json()["stream_id"] == original_stream_id

    stopped_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/stop")
    assert stopped_response.status_code == 200
    assert stopped_response.json()["producer_status"] == "stopped"
    assert stopped_response.json()["stream_status"] == "closed"
    assert orchestration_client.get(f"/api/v1/streams/{original_stream_id}").json()["status"] == "closed"

    reset_response = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/reset")
    assert reset_response.status_code == 200
    reset = reset_response.json()
    assert reset["producer_status"] == "ready"
    assert reset["stream_id"] != original_stream_id
    assert reset["stream_status"] == "unknown"

    # Reset allocates the next ID; the Phase 9 stream is created on resume.
    resumed_after_reset = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/resume")
    assert resumed_after_reset.status_code == 200
    assert resumed_after_reset.json()["stream_id"] == reset["stream_id"]
    assert resumed_after_reset.json()["stream_status"] == "active"
    assert orchestration_client.get(f"/api/v1/streams/{reset['stream_id']}").json()["data_mode"] == expected_mode
    final_stop = orchestration_client.post(f"/api/v1/orchestration/producers/{producer_id}/stop")
    assert final_stop.status_code == 200
