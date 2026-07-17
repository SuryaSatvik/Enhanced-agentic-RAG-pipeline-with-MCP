"""Unit tests for the placeholder services and DI seams."""

from __future__ import annotations

import pytest

from app.auth import AuthContext, Permission, Role, UserIdentity
from app.exceptions import ForbiddenError, SessionNotFoundError, UnauthorizedError
from app.models import ChatRequest, Role as MsgRole
from app.services.agent_service import AgentService, EchoAgentService
from app.services.auth_service import AuthService, PlaceholderAuthService
from app.services.session_service import InMemorySessionService, SessionService


def _auth(subject: str = "alice") -> AuthContext:
    return AuthContext.for_identity(
        UserIdentity(subject=subject, roles=frozenset({Role.USER}))
    )


def test_services_satisfy_protocols() -> None:
    assert isinstance(EchoAgentService(), AgentService)
    assert isinstance(PlaceholderAuthService(), AuthService)
    assert isinstance(InMemorySessionService(), SessionService)


def test_permissions_derived_from_roles() -> None:
    auth = _auth()
    assert auth.has_permission(Permission.CHAT_INVOKE)
    assert not auth.has_permission(Permission.ADMIN_MANAGE)


@pytest.mark.asyncio
async def test_placeholder_auth_anonymous_when_allowed() -> None:
    svc = PlaceholderAuthService(allow_anonymous=True)
    ctx = await svc.authenticate(None)
    assert ctx.identity.subject == "anonymous"


@pytest.mark.asyncio
async def test_placeholder_auth_requires_credential_when_strict() -> None:
    svc = PlaceholderAuthService(allow_anonymous=False)
    with pytest.raises(UnauthorizedError):
        await svc.authenticate(None)


@pytest.mark.asyncio
async def test_session_create_get_and_ownership() -> None:
    svc = InMemorySessionService(ttl_seconds=3600)
    alice, bob = _auth("alice"), _auth("bob")

    session = await svc.get_or_create(None, auth=alice)
    assert session.subject == "alice"

    fetched = await svc.get(session.session_id, auth=alice)
    assert fetched.session_id == session.session_id

    with pytest.raises(ForbiddenError):
        await svc.get(session.session_id, auth=bob)


@pytest.mark.asyncio
async def test_session_end_then_missing() -> None:
    svc = InMemorySessionService()
    alice = _auth("alice")
    session = await svc.get_or_create(None, auth=alice)
    await svc.end(session.session_id, auth=alice)
    with pytest.raises(SessionNotFoundError):
        await svc.get(session.session_id, auth=alice)


@pytest.mark.asyncio
async def test_echo_agent_process_chat() -> None:
    svc = InMemorySessionService()
    alice = _auth("alice")
    session = await svc.get_or_create(None, auth=alice)
    resp = await EchoAgentService().process_chat(
        ChatRequest(message="ping"), auth=alice, session=session
    )
    assert resp.message.role == MsgRole.ASSISTANT
    assert "ping" in resp.message.content


@pytest.mark.asyncio
async def test_echo_agent_stream_chat_ends_with_done() -> None:
    svc = InMemorySessionService()
    alice = _auth("alice")
    session = await svc.get_or_create(None, auth=alice)
    frames = [
        chunk
        async for chunk in EchoAgentService().stream_chat(
            ChatRequest(message="a b c"), auth=alice, session=session
        )
    ]
    assert frames[-1].type == "done"
    assert any(f.type == "token" for f in frames)
