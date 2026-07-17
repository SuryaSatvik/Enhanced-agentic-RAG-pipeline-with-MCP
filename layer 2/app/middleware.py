"""Middleware skeletons and exception handlers.

Cross-cutting concerns that must wrap *every* request live here, kept separate
from route logic. Per the layer's mandate, these are **skeletons**: they
establish the seams (correlation ids, timing, security headers, uniform error
mapping) without implementing real security policy — that belongs to the
security/gateway layers introduced later.

Registered centrally by :func:`register_middleware` so :mod:`app.api` stays
declarative.
"""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.config import Settings
from app.exceptions import AccessPlaneError
from app.models import ErrorResponse
from app.utils.logging import get_logger, request_id_ctx

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign a correlation id, time the request, and log access lines.

    Combines request-id, timing, and access-logging because they share the same
    request lifecycle and a single pass keeps overhead minimal. The id is stored
    in a context var (so logs everywhere are stamped) and echoed back in the
    response header for client-side correlation.
    """

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "%s %s -> handled in %.2fms",
                request.method,
                request.url.path,
                elapsed_ms,
            )
            request_id_ctx.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline security response headers.

    Skeleton only — conservative static headers, no policy engine. A later
    security layer can extend or override these (CSP nonces, HSTS tuning, etc.).
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


def _error_response(exc: AccessPlaneError) -> JSONResponse:
    body = ErrorResponse(
        code=exc.code, message=exc.message, request_id=request_id_ctx.get()
    )
    headers: dict[str, str] = {}
    # Surface Retry-After for rate-limit errors without the security layer ever
    # touching HTTP: it carries the hint as a plain attribute, mapped here.
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after is not None:
        headers["Retry-After"] = str(max(0, int(retry_after) + 1))
    return JSONResponse(
        status_code=exc.http_status, content=body.model_dump(), headers=headers
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Map domain exceptions to uniform :class:`ErrorResponse` envelopes."""

    @app.exception_handler(AccessPlaneError)
    async def _handle_access_plane_error(
        _request: Request, exc: AccessPlaneError
    ) -> JSONResponse:
        logger.warning("AccessPlaneError [%s]: %s", exc.code, exc.message)
        return _error_response(exc)

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        body = ErrorResponse(
            code="internal_error",
            message="An unexpected error occurred.",
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=500, content=body.model_dump())


def register_middleware(app: FastAPI, settings: Settings) -> None:
    """Install all middleware in the correct order.

    Order matters: CORS outermost, then security headers, then request context
    (so timing wraps the actual handler work).
    """
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER, "X-Process-Time-ms"],
    )
