"""Session service — interface + in-memory placeholder.

Sessions are the envelope that ties multiple chat turns from one principal
together so the agent layer can associate multi-turn state downstream. The
access plane owns *creation and lifecycle* of the envelope, nothing about its
contents.

:class:`SessionService` is the Protocol; :class:`InMemorySessionService` is a
process-local implementation suitable for development and single-replica
deployments. A later layer will provide a ``RedisSessionService`` implementing
the same Protocol for horizontally-scaled, shared session state — swapped via DI
with no route changes.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from typing import Protocol, runtime_checkable

from app.auth import AuthContext, SessionContext
from app.exceptions import ForbiddenError, SessionNotFoundError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class SessionService(Protocol):
    """Creates, retrieves, and maintains conversation sessions."""

    async def get_or_create(
        self, session_id: str | None, *, auth: AuthContext
    ) -> SessionContext:
        """Return the existing session or create a new one for the principal."""
        ...

    async def get(self, session_id: str, *, auth: AuthContext) -> SessionContext:
        """Return an existing session, enforcing ownership.

        Raises:
            SessionNotFoundError: If the session is unknown or expired.
            ForbiddenError: If the session is owned by a different principal.
        """
        ...

    async def end(self, session_id: str, *, auth: AuthContext) -> None:
        """Terminate a session."""
        ...


class InMemorySessionService:
    """Process-local session store with idle TTL eviction.

    Thread/async-safe via an :class:`asyncio.Lock`. Intentionally not durable —
    a restart clears sessions. Good enough for local/dev and a single replica;
    replaced by a shared store in a later layer.
    """

    def __init__(self, *, ttl_seconds: int = 3600) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._store: dict[str, SessionContext] = {}
        self._lock = asyncio.Lock()

    def _is_expired(self, session: SessionContext, now: datetime) -> bool:
        return now - session.last_active_at > self._ttl

    async def get_or_create(
        self, session_id: str | None, *, auth: AuthContext
    ) -> SessionContext:
        if session_id:
            try:
                return await self.get(session_id, auth=auth)
            except SessionNotFoundError:
                pass  # fall through and create a fresh session

        new_id = session_id or f"sess_{uuid.uuid4().hex}"
        session = SessionContext(session_id=new_id, subject=auth.identity.subject)
        async with self._lock:
            self._store[new_id] = session
        logger.info("Created session %s for subject %s", new_id, auth.identity.subject)
        return session

    async def get(self, session_id: str, *, auth: AuthContext) -> SessionContext:
        now = datetime.now(timezone.utc)
        async with self._lock:
            session = self._store.get(session_id)
            if session is None or self._is_expired(session, now):
                self._store.pop(session_id, None)
                raise SessionNotFoundError(f"Session {session_id!r} not found.")
            if session.subject != auth.identity.subject:
                raise ForbiddenError("Session does not belong to this principal.")
            refreshed = session.touched()
            self._store[session_id] = refreshed
            return refreshed

    async def end(self, session_id: str, *, auth: AuthContext) -> None:
        # Enforce ownership before deletion.
        await self.get(session_id, auth=auth)
        async with self._lock:
            self._store.pop(session_id, None)
        logger.info("Ended session %s", session_id)
