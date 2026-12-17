"""Phase 9 pytest + FastAPI TestClient verification suite."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings
from predictive_maintenance import ConditionAssessmentEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSED_ALL = PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_preprocessed_all.csv"


@pytest.fixture(scope="module")
def sample_records() -> dict[str, dict]:
    df = pd.read_csv(PREPROCESSED_ALL)
    row_3v = df[df["phase"] == "01-Start 3V"].iloc[0].to_dict()
    row_5v = df[(df["phase"] == "04-Change 5V") & (df["Voltage"] >= 4.2)].iloc[0].to_dict()
    return {"3v": row_3v, "5v": row_5v}


@pytest.fixture()
def client():
    app = create_app()
    with TestClient(app) as tc:
        yield tc


def test_health_readiness_openapi_and_cors(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    ready_body = r_ready.json()
    assert ready_body["ready"] is True
    assert ready_body["model_name"] == "Isolation Forest"
    assert ready_body["feature_group"] == "G3_VIB_ONLY_8_LOG"
    assert ready_body["environment"]["scikit_learn_version"] == "1.5.2"

    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200

    r_cors = client.options(
        "/api/v1/streams",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_cors.status_code == 200
    assert r_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_model_init_failure_returns_503_without_path_leak(tmp_path: Path, sample_records: dict) -> None:
    bad_settings = BackendSettings(bundle_path=tmp_path / "nonexistent_bundle.joblib")
    app = create_app(bad_settings)
    with TestClient(app) as tc:
        r_ready = tc.get("/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["ready"] is False
        assert "nonexistent_bundle" not in r_ready.text

        r_create = tc.post("/api/v1/streams", json={"stream_id": "s_fail"})
        assert r_create.status_code == 503
        assert "nonexistent_bundle" not in r_create.text


def test_input_validation_and_phase8_parity(client: TestClient, sample_records: dict) -> None:
    assert client.post("/api/v1/streams", json={"stream_id": "parity_s", "data_mode": "historical_fair"}).status_code == 201

    # Before ingestion, status/explanations/recommendations return 404
    assert client.get("/api/v1/streams/parity_s/status").status_code == 404
    assert client.get("/api/v1/streams/parity_s/explanations").status_code == 404
    assert client.get("/api/v1/streams/parity_s/recommendations").status_code == 404

    # Parity check against direct Phase 8 engine
    direct_engine = ConditionAssessmentEngine()
    expected = direct_engine.assess_window(sample_records["3v"])
    r_ok = client.post("/api/v1/streams/parity_s/assess", json=sample_records["3v"])
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert abs(body["normality_score"] - expected["normality_score"]) < 1e-12
    assert body["prediction"] == expected["prediction"]
    assert "plain_english_summary" in body and len(body["plain_english_summary"]) > 10
    assert body["telemetry"] is not None
    assert len(body["telemetry"]) == 13
    assert abs(body["telemetry"]["vibration_rms"] - float(sample_records["3v"]["vibration_rms"])) < 1e-12
    assert abs(body["telemetry"]["speed_rpm"] - float(sample_records["3v"]["speed_rpm"])) < 1e-12

    # Negative band power -> 422
    bad_neg = dict(sample_records["3v"], vibration_band_power_0_4000_hz=-0.5)
    assert client.post("/api/v1/streams/parity_s/assess", json=bad_neg).status_code == 422

    # Missing field -> 422
    bad_missing = dict(sample_records["3v"])
    del bad_missing["vibration_rms"]
    assert client.post("/api/v1/streams/parity_s/assess", json=bad_missing).status_code == 422


def test_two_independent_streams_isolation_and_selective_reset(client: TestClient, sample_records: dict) -> None:
    assert client.post("/api/v1/streams", json={"stream_id": "stream_3v", "data_mode": "historical_fair"}).status_code == 201
    assert client.post("/api/v1/streams", json={"stream_id": "stream_5v", "data_mode": "synthetic_controlled"}).status_code == 201

    # Feed 2 windows to 3V stream and 4 windows to 5V stream
    for _ in range(2):
        r_a = client.post("/api/v1/streams/stream_3v/assess", json=sample_records["3v"])
        assert r_a.status_code == 200

    for _ in range(4):
        r_b = client.post("/api/v1/streams/stream_5v/assess", json=sample_records["5v"])
        assert r_b.status_code == 200

    st_a = client.get("/api/v1/streams/stream_3v/status").json()["assessment"]
    st_b = client.get("/api/v1/streams/stream_5v/status").json()["assessment"]

    assert st_a["operating_regime"]["regime"] == "3V_REGIME"
    assert st_a["persistence"]["alert_active"] is False
    assert st_b["operating_regime"]["regime"] == "5V_REGIME"
    assert st_b["persistence"]["alert_active"] is True
    assert st_b["alert_interpretation"] == "PERSISTENT_DEVIATION_UNDER_5V_REGIME"
    assert st_b["actionable_escalation"] is False

    # Independent histories
    hist_a = client.get("/api/v1/streams/stream_3v/history").json()
    hist_b = client.get("/api/v1/streams/stream_5v/history").json()
    assert hist_a["count"] == 2
    assert hist_b["count"] == 4

    # Explanations & recommendations endpoints
    assert client.get("/api/v1/streams/stream_5v/explanations").status_code == 200
    assert client.get("/api/v1/streams/stream_5v/recommendations").status_code == 200

    # Reset stream_5v only -> stream_3v must remain untouched
    r_reset = client.post("/api/v1/streams/stream_5v/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["windows_processed"] == 0
    assert client.get("/api/v1/streams/stream_5v/history").json()["count"] == 0

    st_a_after = client.get("/api/v1/streams/stream_3v").json()
    assert st_a_after["windows_processed"] == 2
    assert st_a_after["history_count"] == 2


def test_stream_close_lifecycle(client: TestClient, sample_records: dict) -> None:
    assert client.post("/api/v1/streams", json={"stream_id": "closable"}).status_code == 201
    assert client.post("/api/v1/streams/closable/assess", json=sample_records["3v"]).status_code == 200

    r_close = client.post("/api/v1/streams/closable/close")
    assert r_close.status_code == 200
    assert r_close.json()["status"] == "closed"

    # Subsequent mutations return 409 Conflict
    assert client.post("/api/v1/streams/closable/assess", json=sample_records["3v"]).status_code == 409
    assert client.post("/api/v1/streams/closable/reset").status_code == 409

    # Read-only audit endpoints remain inspectable
    assert client.get("/api/v1/streams/closable/status").status_code == 200
    assert client.get("/api/v1/streams/closable/history").json()["count"] == 1


def test_bounded_session_registry_and_cleanup(sample_records: dict) -> None:
    settings = BackendSettings(max_active_sessions=2, max_total_sessions=3, closed_session_ttl_seconds=0.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        assert tc.post("/api/v1/streams", json={"stream_id": "s1"}).status_code == 201
        assert tc.post("/api/v1/streams", json={"stream_id": "s2"}).status_code == 201
        # 3rd active stream exceeds max_active_sessions=2
        assert tc.post("/api/v1/streams", json={"stream_id": "s3"}).status_code == 429

        # Closing s1 frees active slot (and TTL=0 cleans closed stream on next create)
        assert tc.post("/api/v1/streams/s1/close").status_code == 200
        assert tc.post("/api/v1/streams", json={"stream_id": "s3"}).status_code == 201


def test_concurrent_requests_thread_safety(client: TestClient, sample_records: dict) -> None:
    assert client.post("/api/v1/streams", json={"stream_id": "conc_3v"}).status_code == 201
    assert client.post("/api/v1/streams", json={"stream_id": "conc_5v"}).status_code == 201

    def send_batch(stream_id: str, rec: dict, n: int) -> list[int]:
        codes = []
        for _ in range(n):
            codes.append(client.post(f"/api/v1/streams/{stream_id}/assess", json=rec).status_code)
        return codes

    with ThreadPoolExecutor(max_workers=4) as pool:
        f1 = pool.submit(send_batch, "conc_3v", sample_records["3v"], 10)
        f2 = pool.submit(send_batch, "conc_5v", sample_records["5v"], 10)
        c1 = f1.result()
        c2 = f2.result()

    assert all(c == 200 for c in c1)
    assert all(c == 200 for c in c2)
    assert client.get("/api/v1/streams/conc_3v").json()["windows_processed"] == 10
    assert client.get("/api/v1/streams/conc_5v").json()["windows_processed"] == 10


def test_unexpected_internal_error_sanitized(sample_records: dict) -> None:
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as tc:
        assert tc.post("/api/v1/streams", json={"stream_id": "err_s"}).status_code == 201
        # Force an unexpected internal error by corrupting the stream's engine reference
        sess = app.state.session_manager._get_session("err_s")
        sess.engine = None  # type: ignore[assignment]
        r = tc.post("/api/v1/streams/err_s/assess", json=sample_records["3v"])
        assert r.status_code == 500
        assert r.json() == {"detail": "Internal server error."}
