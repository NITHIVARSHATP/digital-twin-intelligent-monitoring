"""FastAPI application for the Phase 9 Brushed DC Motor Digital Twin backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Callable, Optional

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import BackendSettings
from backend.orchestration import (
    InvalidScenarioError,
    ProducerAlreadyExistsError,
    ProducerCapacityError,
    ProducerManager,
    ProducerNotFoundError,
    ProducerStateError,
)
from backend.routers.forecast import router as forecast_router
from backend.routers.orchestration import router as orchestration_router
from forecasting.forecast_service import ForecastService
from backend.schemas import (
    AssessmentResponse,
    CreateStreamRequest,
    ExplanationsResponse,
    HealthResponse,
    HistoryResponse,
    MotorStatusResponse,
    ReadinessResponse,
    RecommendationsResponse,
    SessionStateResponse,
    WindowInput,
)
from backend.state import (
    InvalidWindowInputError,
    ModelNotReadyError,
    NoAssessmentsError,
    StreamAlreadyExistsError,
    StreamCapacityError,
    StreamClosedError,
    StreamNotFoundError,
    StreamSessionManager,
)
from predictive_maintenance import ConditionAssessmentEngine


logger = logging.getLogger("motor_twin_backend")


def create_app(
    settings: Optional[BackendSettings] = None,
    api_client_factory: Optional[Callable] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or BackendSettings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.load_error = None
        app.state.engine = None
        try:
            logger.info("Loading Phase 8 ConditionAssessmentEngine...")
            engine = ConditionAssessmentEngine(
                bundle_path=cfg.bundle_path,
                train_csv_path=cfg.train_data_path,
            )
            app.state.engine = engine
            app.state.session_manager = StreamSessionManager(
                base_engine=engine,
                history_limit=cfg.history_limit,
                max_active_sessions=cfg.max_active_sessions,
                max_total_sessions=cfg.max_total_sessions,
                closed_session_ttl_seconds=cfg.closed_session_ttl_seconds,
                abandoned_session_ttl_seconds=cfg.abandoned_session_ttl_seconds,
            )
            logger.info(
                "Model ready: %s (%s)",
                engine.inference.model_name,
                engine.inference.feature_group,
            )
        except Exception as exc:
            logger.exception("Failed to initialize ConditionAssessmentEngine.")
            app.state.load_error = str(exc)
            app.state.session_manager = StreamSessionManager(base_engine=None)

        app.state.forecast_service = None
        try:
            app.state.forecast_service = ForecastService(bundle_path=cfg.forecast_bundle_path)
            logger.info("ForecastService loaded from %s", cfg.forecast_bundle_path)
        except Exception:
            logger.exception("ForecastService failed to load (forecast routes will return 503).")

        app.state.producer_manager = ProducerManager(
            session_manager=app.state.session_manager,
            loopback_url=cfg.orchestration_loopback_url,
            request_deadline_seconds=cfg.orchestration_request_deadline_seconds,
            max_active_producers=cfg.max_active_producers,
            max_total_producers=cfg.max_total_producers,
            api_client_factory=api_client_factory,
        )
        try:
            yield
        finally:
            logger.info("Shutting down active orchestration producers...")
            app.state.producer_manager.stop_all()

    app = FastAPI(
        title=cfg.app_title,
        version=cfg.app_version,
        description=(
            "Software-only predictive-maintenance backend wrapping the Phase 8 "
            "ConditionAssessmentEngine with isolated per-stream persistence."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Scoped Exception Handlers ────────────────────────────────

    @app.exception_handler(ModelNotReadyError)
    async def handle_model_not_ready(_: Request, exc: ModelNotReadyError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(StreamNotFoundError)
    @app.exception_handler(NoAssessmentsError)
    @app.exception_handler(ProducerNotFoundError)
    async def handle_not_found(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(StreamAlreadyExistsError)
    @app.exception_handler(StreamClosedError)
    @app.exception_handler(ProducerAlreadyExistsError)
    @app.exception_handler(ProducerStateError)
    async def handle_conflict(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(StreamCapacityError)
    @app.exception_handler(ProducerCapacityError)
    async def handle_capacity(_: Request, exc: StreamCapacityError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc)})

    @app.exception_handler(InvalidWindowInputError)
    @app.exception_handler(InvalidScenarioError)
    async def handle_invalid_window(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    # ── Health & Readiness ───────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=cfg.app_title,
            version=cfg.app_version,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    @app.get("/ready", response_model=ReadinessResponse, tags=["system"])
    def readiness(request: Request):
        engine: Optional[ConditionAssessmentEngine] = request.app.state.engine
        if engine is None:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(
                    ready=False,
                    detail="Assessment model is not ready.",
                ).model_dump(),
            )
        return ReadinessResponse(
            ready=True,
            model_name=engine.inference.model_name,
            feature_group=engine.inference.feature_group,
            threshold=engine.inference.threshold,
            environment={k: str(v) for k, v in engine.inference.environment.items()},
            detail="Assessment model loaded and ready.",
        )

    # ── Stream Lifecycle & Assessment Routes ─────────────────────

    @app.post(
        "/api/v1/streams",
        response_model=SessionStateResponse,
        status_code=201,
        tags=["streams"],
    )
    def create_stream(request: Request, body: Optional[CreateStreamRequest] = None) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        req = body or CreateStreamRequest()
        return mgr.create_stream(stream_id=req.stream_id, data_mode=req.data_mode)

    @app.get("/api/v1/streams", response_model=list[SessionStateResponse], tags=["streams"])
    def list_streams(request: Request) -> list[dict]:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.list_streams()

    @app.get("/api/v1/streams/{stream_id}", response_model=SessionStateResponse, tags=["streams"])
    def get_stream(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.get_stream_metadata(stream_id)

    @app.post(
        "/api/v1/streams/{stream_id}/assess",
        response_model=AssessmentResponse,
        tags=["assessment"],
    )
    def assess_window(request: Request, stream_id: str, window: WindowInput) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.ingest_window(stream_id, window.model_dump())

    @app.get(
        "/api/v1/streams/{stream_id}/status",
        response_model=MotorStatusResponse,
        tags=["motor"],
    )
    def get_motor_status(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.get_latest(stream_id)

    @app.get(
        "/api/v1/streams/{stream_id}/history",
        response_model=HistoryResponse,
        tags=["motor"],
    )
    def get_motor_history(
        request: Request,
        stream_id: str,
        limit: int = Query(default=50, ge=1, le=250),
    ) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        items = mgr.get_history(stream_id, limit=limit)
        return {"stream_id": stream_id, "count": len(items), "items": items}

    @app.get(
        "/api/v1/streams/{stream_id}/explanations",
        response_model=ExplanationsResponse,
        tags=["motor"],
    )
    def get_motor_explanations(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        latest = mgr.get_latest(stream_id)["assessment"]
        return {
            "stream_id": stream_id,
            "provisional_category": latest["provisional_category"],
            "alert_interpretation": latest["alert_interpretation"],
            "plain_english_summary": latest["plain_english_summary"],
            "vibration_deviations": latest["vibration_deviations"],
            "operating_context_changes": latest["operating_context_changes"],
        }

    @app.get(
        "/api/v1/streams/{stream_id}/recommendations",
        response_model=RecommendationsResponse,
        tags=["motor"],
    )
    def get_motor_recommendations(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        latest = mgr.get_latest(stream_id)["assessment"]
        return {
            "stream_id": stream_id,
            "provisional_category": latest["provisional_category"],
            "alert_interpretation": latest["alert_interpretation"],
            "actionable_escalation": latest["actionable_escalation"],
            "plain_english_summary": latest["plain_english_summary"],
            "recommendations": latest["recommendations"],
        }

    @app.post(
        "/api/v1/streams/{stream_id}/reset",
        response_model=SessionStateResponse,
        tags=["streams"],
    )
    def reset_stream(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.reset_stream(stream_id)

    @app.post(
        "/api/v1/streams/{stream_id}/close",
        response_model=SessionStateResponse,
        tags=["streams"],
    )
    def close_stream(request: Request, stream_id: str) -> dict:
        mgr: StreamSessionManager = request.app.state.session_manager
        return mgr.close_stream(stream_id)

    app.include_router(orchestration_router)
    app.include_router(forecast_router)

    return app


app = create_app()
