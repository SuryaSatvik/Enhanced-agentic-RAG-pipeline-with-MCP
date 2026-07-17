"""Authentication & authorization domain types.

This module defines the *shape* of identity in the system, not its enforcement
mechanism. The concrete strategy today is a permissive placeholder
(:class:`~app.services.auth_service.PlaceholderAuthService`), but the types here
are modelled as if OIDC/OAuth2/JWT were already present so that swapping the
strategy later requires **no change** to routes, services, or models.

Key types:

* :class:`Role` / :class:`Permission` — coarse RBAC primitives.
* :class:`UserIdentity` — *who* the caller is (subject, email, roles).
* :class:`AuthContext` — the authenticated principal for a single request,
  including raw credential material and resolved permissions.
* :class:`SessionContext` — a longer-lived conversation/session envelope that
  spans multiple requests from the same principal.

These are immutable value objects: once built by the auth/session services they
are passed down read-only, which keeps reasoning about a request simple.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import FrozenSet

from pydantic import BaseModel, ConfigDict, Field


class Role(str, enum.Enum):
    """Coarse-grained roles. Extend as the authorization model matures."""

    ANONYMOUS = "anonymous"
    USER = "user"
    ANALYST = "analyst"
    ADMIN = "admin"


class Permission(str, enum.Enum):
    """Fine-grained permissions checked at route/service boundaries.

    Permissions — not roles — should be checked in code. Roles map to
    permission sets (:data:`ROLE_PERMISSIONS`) so the mapping can evolve
    centrally without touching every check site.
    """

    CHAT_INVOKE = "chat:invoke"
    CHAT_STREAM = "chat:stream"
    SESSION_READ = "session:read"
    SESSION_WRITE = "session:write"
    ADMIN_MANAGE = "admin:manage"


# Central role → permission mapping. Owned here; checked everywhere.
ROLE_PERMISSIONS: dict[Role, FrozenSet[Permission]] = {
    Role.ANONYMOUS: frozenset(),
    Role.USER: frozenset(
        {Permission.CHAT_INVOKE, Permission.CHAT_STREAM, Permission.SESSION_READ}
    ),
    Role.ANALYST: frozenset(
        {
            Permission.CHAT_INVOKE,
            Permission.CHAT_STREAM,
            Permission.SESSION_READ,
            Permission.SESSION_WRITE,
        }
    ),
    Role.ADMIN: frozenset(Permission),  # all permissions
}


def permissions_for_roles(roles: frozenset[Role]) -> frozenset[Permission]:
    """Resolve the union of permissions granted by a set of roles."""
    resolved: set[Permission] = set()
    for role in roles:
        resolved |= ROLE_PERMISSIONS.get(role, frozenset())
    return frozenset(resolved)


class UserIdentity(BaseModel):
    """Stable identity of a caller, independent of any single request.

    Maps cleanly onto OIDC claims: ``subject`` ↔ ``sub``, ``email`` ↔ ``email``,
    ``display_name`` ↔ ``name``. When the real IdP is wired, the auth service
    populates this from a verified token instead of a placeholder.
    """

    model_config = ConfigDict(frozen=True)

    subject: str = Field(description="Unique, stable principal id (IdP 'sub').")
    email: str | None = Field(default=None)
    display_name: str | None = Field(default=None)
    roles: frozenset[Role] = Field(default_factory=lambda: frozenset({Role.USER}))

    @property
    def is_anonymous(self) -> bool:
        return self.roles == frozenset({Role.ANONYMOUS}) or not self.roles


class AuthContext(BaseModel):
    """Authenticated principal for the lifetime of a single request.

    Carries the resolved identity, the credential material it was derived from
    (opaque to this layer), and the flattened permission set so downstream code
    performs cheap membership checks rather than recomputing role expansions.
    """

    model_config = ConfigDict(frozen=True)

    identity: UserIdentity
    credential: str | None = Field(
        default=None,
        description="Raw bearer/credential material; opaque placeholder for now.",
        repr=False,  # keep secrets out of __repr__/logs
    )
    permissions: frozenset[Permission] = Field(default_factory=frozenset)
    authenticated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def has_permission(self, permission: Permission) -> bool:
        """Return True if the principal holds the given permission."""
        return permission in self.permissions

    @classmethod
    def for_identity(
        cls, identity: UserIdentity, credential: str | None = None
    ) -> "AuthContext":
        """Build a context, deriving permissions from the identity's roles."""
        return cls(
            identity=identity,
            credential=credential,
            permissions=permissions_for_roles(identity.roles),
        )


class SessionContext(BaseModel):
    """A conversation session spanning multiple requests from one principal.

    The session is the unit the access plane hands to the agent layer so that
    multi-turn state (history, memory handles) can be associated downstream.
    The access plane only *owns the envelope* — it does not interpret contents.
    """

    model_config = ConfigDict(frozen=True)

    session_id: str
    subject: str = Field(description="Owning principal (UserIdentity.subject).")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_active_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def touched(self) -> "SessionContext":
        """Return a copy with ``last_active_at`` advanced to now (immutably)."""
        return self.model_copy(
            update={"last_active_at": datetime.now(timezone.utc)}
        )
