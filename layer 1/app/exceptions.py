"""Domain exceptions for the access plane.

A small, explicit exception hierarchy lets routes and services raise
*meaning* (``UnauthorizedError``) instead of transport details (``HTTP 401``).
The exception-handling middleware (:mod:`app.middleware`) is the single place
that maps these to HTTP responses, so transport concerns never leak into
business code and the mapping stays consistent.

Every exception carries a stable, machine-readable :attr:`code` so clients can
branch on errors without string-matching human messages.
"""

from __future__ import annotations

from http import HTTPStatus


class AccessPlaneError(Exception):
    """Base class for all errors raised within the access plane.

    Attributes:
        message: Human-readable description (safe to log).
        code: Stable machine-readable identifier (e.g. ``"unauthorized"``).
        http_status: HTTP status the middleware should return.
    """

    code: str = "access_plane_error"
    http_status: int = HTTPStatus.INTERNAL_SERVER_ERROR

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.__class__.__doc__ or self.code
        super().__init__(self.message)


class ValidationError(AccessPlaneError):
    """The request was structurally valid but semantically unacceptable."""

    code = "validation_error"
    http_status = HTTPStatus.UNPROCESSABLE_ENTITY


class UnauthorizedError(AccessPlaneError):
    """Authentication is missing or invalid."""

    code = "unauthorized"
    http_status = HTTPStatus.UNAUTHORIZED


class ForbiddenError(AccessPlaneError):
    """The caller is authenticated but lacks the required permission."""

    code = "forbidden"
    http_status = HTTPStatus.FORBIDDEN


class SessionNotFoundError(AccessPlaneError):
    """The referenced session does not exist or has expired."""

    code = "session_not_found"
    http_status = HTTPStatus.NOT_FOUND


class AgentUnavailableError(AccessPlaneError):
    """The downstream Agent Orchestrator could not be reached or is not wired."""

    code = "agent_unavailable"
    http_status = HTTPStatus.SERVICE_UNAVAILABLE
