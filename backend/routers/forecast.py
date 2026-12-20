"""FastAPI router for Phase 12 short-horizon vibration forecasting (NOT RUL)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas import ForecastPredictRequest, ForecastResponse
from backend.state import StreamSessionManager
from forecasting.forecast_service import ForecastService


router = APIRouter(tags=["forecast"])


def _require_forecaster(request: Request) -> ForecastService:
    svc: Optional[ForecastService] = getattr(request.app.state, "forecast_service", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="Forecast service is not available.")
    return svc


@router.get("/api/v1/forecast/info")
def forecast_info(request: Request) -> dict:
    return _require_forecaster(request).get_info()


@router.post("/api/v1/forecast/predict", response_model=ForecastResponse)
def forecast_predict(request: Request, body: ForecastPredictRequest) -> dict:
    svc = _require_forecaster(request)
    try:
        return svc.predict(feature=body.feature, observations=body.observations)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/v1/streams/{stream_id}/forecast", response_model=ForecastResponse)
def stream_forecast(
    request: Request,
    stream_id: str,
    feature: str = Query(default="vibration_rms"),
) -> dict:
    svc = _require_forecaster(request)
    mgr: StreamSessionManager = request.app.state.session_manager
    history = mgr.get_history(stream_id, limit=svc.lookback)
    if len(history) < svc.lookback:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Stream '{stream_id}' has only {len(history)} windows; "
                f"at least {svc.lookback} windows are required to forecast '{feature}'."
            ),
        )
    observations = []
    for item in history:
        telemetry = item.get("telemetry")
        if telemetry is None or feature not in telemetry:
            raise HTTPException(
                status_code=422,
                detail=f"Telemetry feature '{feature}' unavailable in stream '{stream_id}' history.",
            )
        observations.append(float(telemetry[feature]))
    try:
        return svc.predict(feature=feature, observations=observations)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
