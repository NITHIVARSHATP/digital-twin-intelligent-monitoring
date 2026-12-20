"""FastAPI router for Phase 12 replay and controlled simulation orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.orchestration import ProducerManager
from backend.schemas import (
    ProducerStatusResponse,
    ReplayCatalogResponse,
    ScenarioInfoResponse,
    StartReplayRequest,
    StartSimulationRequest,
)


router = APIRouter(prefix="/api/v1/orchestration", tags=["orchestration"])


def _get_manager(request: Request) -> ProducerManager:
    return request.app.state.producer_manager


@router.get("/scenarios", response_model=list[ScenarioInfoResponse])
def list_scenarios(request: Request) -> list[dict]:
    return _get_manager(request).list_scenarios()


@router.get("/replay/catalog", response_model=ReplayCatalogResponse)
def replay_catalog(request: Request) -> dict:
    return _get_manager(request).get_replay_catalog()


@router.get("/producers", response_model=list[ProducerStatusResponse])
def list_producers(request: Request) -> list[dict]:
    return _get_manager(request).list_producers()


@router.get("/producers/{producer_id}", response_model=ProducerStatusResponse)
def get_producer(request: Request, producer_id: str) -> dict:
    return _get_manager(request).get_producer(producer_id)


@router.post("/replay/start", response_model=ProducerStatusResponse, status_code=201)
def start_replay(request: Request, body: StartReplayRequest | None = None) -> dict:
    req = body or StartReplayRequest()
    return _get_manager(request).start_replay(
        producer_id=req.producer_id,
        stream_id=req.stream_id,
        speed=req.speed,
        max_windows=req.max_windows,
    )


@router.post("/simulation/start", response_model=ProducerStatusResponse, status_code=201)
def start_simulation(request: Request, body: StartSimulationRequest) -> dict:
    return _get_manager(request).start_simulation(
        scenario=body.scenario,
        producer_id=body.producer_id,
        stream_id=body.stream_id,
        seed=body.seed,
        speed=body.speed,
        max_windows=body.max_windows,
    )


@router.post("/producers/{producer_id}/pause", response_model=ProducerStatusResponse)
def pause_producer(request: Request, producer_id: str) -> dict:
    return _get_manager(request).pause_producer(producer_id)


@router.post("/producers/{producer_id}/resume", response_model=ProducerStatusResponse)
def resume_producer(request: Request, producer_id: str) -> dict:
    return _get_manager(request).resume_producer(producer_id)


@router.post("/producers/{producer_id}/stop", response_model=ProducerStatusResponse)
def stop_producer(request: Request, producer_id: str) -> dict:
    return _get_manager(request).stop_producer(producer_id)


@router.post("/producers/{producer_id}/reset", response_model=ProducerStatusResponse)
def reset_producer(request: Request, producer_id: str) -> dict:
    return _get_manager(request).reset_producer(producer_id)
