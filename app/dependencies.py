"""Dependency-injection wiring (native FastAPI ``Depends``).

This module is the *composition root* of the access plane: the one place that
decides which concrete implementation backs each interface. Everything else
depends on abstractions and receives them through ``Depends(...)``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header

from app.auth import AuthContext, Permission, SessionContext
from app.config import Settings, get_settings
from app.exceptions import ForbiddenError, RateLimitedError, RequestBlockedError
from app.models import ChatRequest
from app.services.agent_service import AgentService, EchoAgentService
from app.services.auth_service import AuthService, PlaceholderAuthService
from app.services.session_service import InMemorySessionService, SessionService
from app.security.audit import AuditSink, LoggingAuditSink
from app.security.firewall import (
    AllowAllClassifier,
    InjectionClassifier,
    LLMInjectionClassifier,
)
from app.security.gateway import SecurityGateway
from app.security.llm import ClassifierLLM, OllamaClassifierLLM, StubClassifierLLM
from app.security.ratelimit import InMemoryTokenBucketRateLimiter, RateLimiter
from app.security.redaction import Redactor
from app.security.types import BlockReason, Decision, GatewayDecision, RiskLevel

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
# Layer 2 — Gateway & Security Plane providers
#
# Each control is built behind its Protocol. Swapping any implementation (Redis
# limiter, real ML classifier, Claude backend, DB audit sink) means editing only
# the relevant provider here — routes and the gateway are untouched.
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_rate_limiter() -> RateLimiter:
    """Provide the per-principal rate limiter (singleton holds bucket state)."""
    settings = get_settings()
    return InMemoryTokenBucketRateLimiter(
        capacity=settings.rate_limit_capacity,
        refill_per_second=settings.rate_limit_refill_per_second,
    )


@lru_cache(maxsize=1)
def get_classifier_llm() -> ClassifierLLM:
    """Provide the model backend for the firewall.

    Defaults to the offline deterministic stub when no model endpoint is
    configured, so neither tests nor local dev require a running model. Set
    ``APP_CLASSIFIER_BASE_URL`` to point at Ollama (baseline stack) or, later,
    swap this provider for a Claude-backed client.
    """
    settings = get_settings()
    if settings.classifier_base_url:
        return OllamaClassifierLLM(
            base_url=settings.classifier_base_url, model=settings.classifier_model
        )
    return StubClassifierLLM()


@lru_cache(maxsize=1)
def get_injection_classifier() -> InjectionClassifier:
    """Provide the input-firewall classifier."""
    settings = get_settings()
    if not settings.firewall_enabled:
        return AllowAllClassifier()
    return LLMInjectionClassifier(
        get_classifier_llm(),
        timeout_s=settings.firewall_timeout_seconds,
        fail_closed=settings.firewall_fail_closed,
    )


@lru_cache(maxsize=1)
def get_audit_sink() -> AuditSink:
    """Provide the security audit destination."""
    return LoggingAuditSink()


@lru_cache(maxsize=1)
def get_redactor() -> Redactor:
    """Provide the PII/secret redactor (stateless singleton)."""
    return Redactor()


@lru_cache(maxsize=1)
def get_security_gateway() -> SecurityGateway:
    """Compose the security controls into the request gateway."""
    settings = get_settings()
    return SecurityGateway(
        rate_limiter=get_rate_limiter(),
        classifier=get_injection_classifier(),
        audit_sink=get_audit_sink(),
        redactor=get_redactor(),
        block_risk=RiskLevel(settings.firewall_block_risk),
        audit_allow=settings.audit_allow_decisions,
    )


SecurityGatewayDep = Annotated[SecurityGateway, Depends(get_security_gateway)]


# --------------------------------------------------------------------------- #
# Request-scoped dependencies
# --------------------------------------------------------------------------- #
async def get_auth_context(
    auth_service: AuthServiceDep,
    authorization: Annotated[str | None, Header()] = None,
) -> AuthContext:
    """Resolve the per-request :class:`AuthContext` from the ``Authorization`` header."""
    credential: str | None = None
    if authorization:
        scheme, _, token = authorization.partition(" ")
        credential = token or scheme
    return await auth_service.authenticate(credential)


AuthContextDep = Annotated[AuthContext, Depends(get_auth_context)]


def require_permission(permission: Permission):
    """Build a dependency that enforces a single :class:`Permission`."""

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


# --------------------------------------------------------------------------- #
# Layer 2 — gateway enforcement (request-scoped)
# --------------------------------------------------------------------------- #
async def enforce_security_gateway(
    request: ChatRequest,
    auth: AuthContextDep,
    gateway: SecurityGatewayDep,
    settings: SettingsDep,
) -> GatewayDecision:
    """Run the security gateway for a chat turn and enforce its decision.

    This is the single integration point between the access plane and Layer 2.
    It runs *before* the route delegates to the ``AgentService`` (so nothing
    downstream — and no model — is reached for a blocked request) and translates
    a blocking :class:`~app.security.types.GatewayDecision` into the appropriate
    domain exception. A non-blocking decision is returned so the route can
    forward the FLAG annotation downstream when the agent layer exists.

    The whole gateway is skippable via ``APP_SECURITY_ENABLED=false``.
    """
    if not settings.security_enabled:
        return GatewayDecision(decision=Decision.ALLOW)

    decision = await gateway.evaluate(
        subject=auth.identity.subject,
        session_id=request.session_id,
        message=request.message,
    )

    if decision.decision is Decision.BLOCK:
        if decision.block_reason is BlockReason.RATE_LIMITED:
            raise RateLimitedError(
                decision.message,
                retry_after_seconds=decision.retry_after_seconds,
            )
        raise RequestBlockedError(
            decision.message,
            reason=decision.block_reason.value if decision.block_reason else None,
            correlation_id=decision.correlation_id,
        )

    return decision


GatewayDecisionDep = Annotated[GatewayDecision, Depends(enforce_security_gateway)]
