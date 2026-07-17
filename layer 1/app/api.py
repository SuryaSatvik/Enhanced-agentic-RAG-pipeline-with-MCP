"""FastAPI application — the HTTP/WebSocket entry point.

Routes here are intentionally thin: each one validates input (via Pydantic +
dependencies), resolves auth/session through injected services, delegates the
actual work to the :class:`~app.services.agent_service.AgentService`, and shapes
the response. There is **no** business logic, retrieval, planning, or prompt
construction in this file — by architectural mandate.

The application is built by :func:`create_app`, an app *factory*. A factory
(rather than a module-level ``app``) keeps construction explicit and lets tests
build isolated instances with overridden dependencies.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, WebSocket, WebSocketDisconnect

from app import __version__
from app.config import Settings, get_settings
from app.dependencies import (
    AgentServiceDep,
    AuthContextDep,
    SessionServiceDep,
    get_session_context,
    require_permission,
)
from app.auth import Permission, SessionContext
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

# Process start time for uptime reporting.
_STARTED_AT = time.monotonic()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Application lifespan: startup/shutdown hooks.

    The seam where later layers will open/close connection pools (Redis,
    Postgres, the agent transport). Today it only logs.
    """
    settings: Settings = app.state.settings
    logger.info("Access plane starting (env=%s)", settings.environment)
    yield
    logger.info("Access plane shutting down")


# --------------------------------------------------------------------------- #
# Routers
# --------------------------------------------------------------------------- #
ops_router = APIRouter(tags=["ops"])
chat_router = APIRouter(tags=["chat"])


@ops_router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Liveness/readiness probe. Reports environment and uptime."""
    return HealthResponse(
        environment=settings.environment,
        uptime_seconds=time.monotonic() - _STARTED_AT,
    )


@ops_router.get("/version", response_model=VersionResponse)
async def version(settings: Settings = Depends(get_settings)) -> VersionResponse:
    """Report service name, version, and environment."""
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
    session: SessionContext = Depends(get_session_context),
) -> ChatResponse:
    """Process a single chat turn.

    Validates the request, enforces the ``chat:invoke`` permission, resolves the
    session, and delegates to the agent service. Returns the agent's response
    unchanged. No reasoning happens here.
    """
    return await agent.process_chat(request, auth=auth, session=session)


@chat_router.websocket("/ws/chat")
async def chat_stream(
    websocket: WebSocket,
    agent: AgentServiceDep,
    auth: AuthContextDep,
    session_service: SessionServiceDep,
) -> None:
    """Stream chat responses frame-by-frame over a WebSocket.

    Protocol: the client sends a JSON :class:`ChatRequest`; the server streams
    :class:`StreamChunk` JSON frames, terminating with ``type == "done"`` (or
    ``type == "error"``). The route only relays frames produced by the agent
    service — it never generates content itself.
    """
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            request = ChatRequest.model_validate(payload)
            session = await session_service.get_or_create(
                request.session_id, auth=auth
            )
            async for chunk in agent.stream_chat(
                request, auth=auth, session=session
            ):
                await websocket.send_json(chunk.model_dump(mode="json"))
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: subject=%s", auth.identity.subject)
    except Exception as exc:  # noqa: BLE001 - relay error frame, then close
        logger.exception("WebSocket error: %s", exc)
        error = StreamChunk(
            type="error", session_id="", delta=None, error=None
        )
        await websocket.send_json(error.model_dump(mode="json"))
        await websocket.close(code=1011)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application.

    Args:
        settings: Optional explicit settings (tests pass overrides); falls back
            to the cached :func:`get_settings`.

    Returns:
        A fully wired :class:`FastAPI` instance.
    """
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
    # Make the injected settings authoritative everywhere DI resolves them,
    # so routes and tests share one configuration source of truth.
    app.dependency_overrides[get_settings] = lambda: settings

    register_middleware(app, settings)
    register_exception_handlers(app)

    app.include_router(ops_router)
    app.include_router(chat_router)
    return app


# Default ASGI app for `uvicorn app.api:app`. Tests build their own via create_app().
app = create_app()
