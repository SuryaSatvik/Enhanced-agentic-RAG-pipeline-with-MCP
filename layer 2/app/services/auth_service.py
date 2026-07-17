"""Authentication service — interface + permissive placeholder.

The :class:`AuthService` Protocol defines how the access plane turns raw
credential material (a bearer token, a cookie, nothing at all) into an
:class:`~app.auth.AuthContext`. Today the only implementation is
:class:`PlaceholderAuthService`, which trusts the caller and fabricates a user.

When OIDC/OAuth2/JWT is introduced, a ``JwtAuthService`` will implement the same
Protocol — verifying signatures, checking issuer/audience, mapping claims to
:class:`~app.auth.UserIdentity` — and be swapped in via DI with **zero** changes
to routes or dependencies.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.auth import AuthContext, Role, UserIdentity
from app.exceptions import UnauthorizedError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class AuthService(Protocol):
    """Resolves credentials into an authenticated principal."""

    async def authenticate(self, credential: str | None) -> AuthContext:
        """Validate ``credential`` and return an :class:`AuthContext`.

        Raises:
            UnauthorizedError: When authentication is required and fails.
        """
        ...


class PlaceholderAuthService:
    """Permissive placeholder auth.

    Behaviour (clearly non-production, by design):

    * If a credential string is supplied, it is treated as the user's subject.
    * If none is supplied, an anonymous-but-usable ``USER`` identity is minted.

    This unblocks the rest of the access plane while keeping the *interface*
    identical to what a real verifier will expose.
    """

    def __init__(self, *, allow_anonymous: bool = True) -> None:
        self._allow_anonymous = allow_anonymous

    async def authenticate(self, credential: str | None) -> AuthContext:
        if not credential:
            if not self._allow_anonymous:
                raise UnauthorizedError("Credential required.")
            identity = UserIdentity(
                subject="anonymous",
                display_name="Anonymous User",
                roles=frozenset({Role.USER}),
            )
            return AuthContext.for_identity(identity, credential=None)

        # Placeholder: trust the credential as the subject id.
        identity = UserIdentity(
            subject=credential,
            display_name=credential,
            roles=frozenset({Role.USER}),
        )
        logger.debug("Placeholder auth resolved subject=%s", identity.subject)
        return AuthContext.for_identity(identity, credential=credential)
