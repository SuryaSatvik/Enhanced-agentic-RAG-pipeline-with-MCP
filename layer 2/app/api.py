"""FastAPI application — the HTTP/WebSocket entry point."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, WebSocket, WebSocketDisconnect

from app import __version__
from app.config import Settings, get_settings
from app.dependencies import (
    AgentServiceDep,
    AuthContextDep,
    GatewayDecisionDep,
    SecurityGatewayDep,
    SessionServiceDep,
    get_agent_service,
    get_auth_context,
    get_session_context,
    require_permission,
)
from app.auth import AuthContext, Permission, SessionContext
from app.security.types import Decision
from app.middleware import register_exception_handlers, register_middleware
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    StreamChunk,
    VersionResponse,
)
from app.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)
_STARTED_AT = time.monotonic()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    logger.info("Access plane starting (env=%s)", settings.environment)
    yield
    logger.info("Access plane shutting down")


ops_router = APIRouter(tags=["ops"])
chat_router = APIRouter(tags=["chat"])


@ops_router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        environment=settings.environment,
        uptime_seconds=time.monotonic() - _STARTED_AT,
    )


@ops_router.get("/version", response_model=VersionResponse)
async def version(settings: Settings = Depends(get_settings)) -> VersionResponse:
    return VersionResponse(
        name=settings.app_name,
        version=__version__,
        environment=settings.environment,
    )


@chat_router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_permission(Permission.CHAT_INVOKE))],
)
async def chat(
    request: ChatRequest,
    agent: AgentServiceDep,
    auth: AuthContextDep,
    gateway_decision: GatewayDecisionDep,
    session: SessionContext = Depends(get_session_context),
) -> ChatResponse:
    if gateway_decision.decision is Decision.FLAG:
        logger.info(
            "Forwarding flagged request: subject=%s correlation=%s",
            auth.identity.subject,
            gateway_decision.correlation_id,
        )
    return await agent.process_chat(request, auth=auth, session=session)


@chat_router.websocket("/ws/chat")
async def chat_stream(
    websocket: WebSocket,
    agent: AgentServiceDep,
    auth: AuthContextDep,
    gateway: SecurityGatewayDep,
    session_service: SessionServiceDep,
) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            request = ChatRequest.model_validate(payload)

            decision = await gateway.evaluate(
                subject=auth.identity.subject,
                session_id=request.session_id,
                message=request.message,
            )
            if decision.decision is Decision.BLOCK:
                await websocket.send_json(
                    StreamChunk(
                        type="error",
                        session_id=request.session_id or "",
                        delta=decision.message,
                    ).model_dump(mode="json")
                )
                continue

            session = await session_service.get_or_create(
                request.session_id, auth=auth
            )
            async for chunk in agent.stream_chat(
                request, auth=auth, session=session
            ):
                await websocket.send_json(chunk.model_dump(mode="json"))
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: subject=%s", auth.identity.subject)
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket error: %s", exc)
        error = StreamChunk(type="error", session_id="", delta=None, error=None)
        await websocket.send_json(error.model_dump(mode="json"))
        await websocket.close(code=1011)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.json_logs)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Client & Access Plane (Layer 1) of the Agentic RAG system.",
        lifespan=_lifespan,
        debug=settings.debug,
    )
    app.state.settings = settings
    app.dependency_overrides[get_settings] = lambda: settings

    register_middleware(app, settings)
    register_exception_handlers(app)

    app.include_router(ops_router)
    app.include_router(chat_router)
    return app


app = create_app()
