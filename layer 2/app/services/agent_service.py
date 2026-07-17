"""Agent service boundary — the seam to the rest of the architecture.

This is the single most important interface in the access plane. It is the
*only* door through which the access plane talks to everything downstream
(LangGraph orchestration, Claude, MCP servers, retrieval, tools). Routes call
these methods and nothing else; they have no idea what is behind the door.

The contract is intentionally tiny and transport-shaped:

* :meth:`AgentService.process_chat` — request/response for a single turn.
* :meth:`AgentService.stream_chat` — incremental streaming of the same turn.

The included :class:`EchoAgentService` is a **stub**: it implements the contract
without any reasoning, retrieval, planning, prompts, or LangGraph. It exists so
the access plane is runnable and testable end-to-end today, and so the real
implementation has a precise target to satisfy tomorrow.
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Protocol, runtime_checkable

from app.auth import AuthContext, SessionContext
from app.models import (
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    Role,
    StreamChunk,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class AgentService(Protocol):
    """Interface the access plane depends on to reach the agent layer.

    Implementations live in *later* architecture layers. This layer must only
    ever program against this Protocol — never a concrete agent class.
    """

    async def process_chat(
        self,
        request: ChatRequest,
        *,
        auth: AuthContext,
        session: SessionContext,
    ) -> ChatResponse:
        """Process one chat turn and return the complete response.

        Args:
            request: The validated inbound request.
            auth: Authenticated principal for this request.
            session: The session this turn belongs to.

        Returns:
            A fully-formed :class:`ChatResponse`.
        """
        ...

    def stream_chat(
        self,
        request: ChatRequest,
        *,
        auth: AuthContext,
        session: SessionContext,
    ) -> AsyncIterator[StreamChunk]:
        """Stream one chat turn as a sequence of :class:`StreamChunk` frames.

        Returns an async iterator; the final frame should have ``type == "done"``.
        """
        ...


class EchoAgentService:
    """Placeholder :class:`AgentService` with no business logic.

    It echoes the user's message back. This keeps the access plane fully
    functional and lets us exercise the request/response and streaming paths
    without coupling to any downstream component. **Replace, do not extend**,
    when the real agent layer arrives.
    """

    async def process_chat(
        self,
        request: ChatRequest,
        *,
        auth: AuthContext,
        session: SessionContext,
    ) -> ChatResponse:
        logger.info(
            "process_chat stub: subject=%s session=%s",
            auth.identity.subject,
            session.session_id,
        )
        reply = ConversationMessage(
            role=Role.ASSISTANT,
            content=f"(stub) You said: {request.message}",
        )
        # tool_calls / evidence intentionally empty: this layer produces neither.
        return ChatResponse(message=reply, session_id=session.session_id)

    async def stream_chat(
        self,
        request: ChatRequest,
        *,
        auth: AuthContext,
        session: SessionContext,
    ) -> AsyncIterator[StreamChunk]:
        logger.info(
            "stream_chat stub: subject=%s session=%s",
            auth.identity.subject,
            session.session_id,
        )
        text = f"(stub) You said: {request.message}"
        for token in text.split(" "):
            await asyncio.sleep(0)  # cooperative yield; mimics async streaming
            yield StreamChunk(
                type="token", session_id=session.session_id, delta=token + " "
            )
        yield StreamChunk(type="done", session_id=session.session_id)
