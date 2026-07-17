"""Dependency-injection wiring (native FastAPI ``Depends``).

This module is the *composition root* of the access plane: the one place that
decides which concrete implementation backs each interface. Everything else
depends on abstractions and receives them through ``Depends(...)``.

Why native FastAPI DI (over a container library):

* zero extra dependencies and idiomatic for FastAPI,
* trivially testable — tests call ``app.dependency_overrides[...] = ...`` to
  swap any provider,
* singletons are expressed with :func:`functools.lru_cache`, request-scoped
  values as plain dependency functions.

Swapping ``EchoAgentService`` for a LangGraph-backed agent later means editing
*only* :func:`get_agent_service` (or overriding it) — no route touches a
concrete class.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header

from app.auth import AuthContext, Permission, SessionContext
from app.config import Settings, get_settings
from app.exceptions import ForbiddenError
from app.models import ChatRequest
from app.services.agent_service import AgentService, EchoAgentService
from app.services.auth_service import AuthService, PlaceholderAuthService
from app.services.session_service import InMemorySessionService, SessionService

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
SettingsDep = Annotated[Settings, Depends(get_settings)]


# --------------------------------------------------------------------------- #
# Service providers (singletons within the process)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_auth_service() -> AuthService:
    """Provide the :class:`AuthService`. Swap implementation here later."""
    return PlaceholderAuthService(allow_anonymous=True)


@lru_cache(maxsize=1)
def get_session_service() -> SessionService:
    """Provide the :class:`SessionService` (singleton holds in-memory state)."""
    return InMemorySessionService(ttl_seconds=get_settings().session_ttl_seconds)


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """Provide the :class:`AgentService`. Replace with the real agent later."""
    return EchoAgentService()


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
SessionServiceDep = Annotated[SessionService, Depends(get_session_service)]
AgentServiceDep = Annotated[AgentService, Depends(get_agent_service)]


# --------------------------------------------------------------------------- #
# Request-scoped dependencies
# --------------------------------------------------------------------------- #
async def get_auth_context(
    auth_service: AuthServiceDep,
    authorization: Annotated[str | None, Header()] = None,
) -> AuthContext:
    """Resolve the per-request :class:`AuthContext` from the ``Authorization`` header.

    Extracts a bearer credential (placeholder parsing) and delegates validation
    to the :class:`AuthService`. Routes depend on this, never on raw headers.
    """
    credential: str | None = None
    if authorization:
        scheme, _, token = authorization.partition(" ")
        credential = token or scheme  # tolerate bare tokens during placeholder phase
    return await auth_service.authenticate(credential)


AuthContextDep = Annotated[AuthContext, Depends(get_auth_context)]


def require_permission(permission: Permission):
    """Build a dependency that enforces a single :class:`Permission`.

    Usage::

        @router.post(..., dependencies=[Depends(require_permission(Permission.CHAT_INVOKE))])
    """

    async def _checker(auth: AuthContextDep) -> AuthContext:
        if not auth.has_permission(permission):
            raise ForbiddenError(f"Missing permission: {permission.value}")
        return auth

    return _checker


async def get_session_context(
    request: ChatRequest,
    auth: AuthContextDep,
    session_service: SessionServiceDep,
) -> SessionContext:
    """Resolve (or create) the :class:`SessionContext` for a chat request."""
    return await session_service.get_or_create(request.session_id, auth=auth)
