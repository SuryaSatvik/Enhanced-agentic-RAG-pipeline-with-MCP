"""Transport (wire) models for the access plane.

These Pydantic models define the **public contract** of the HTTP/WebSocket API:
what clients send and receive, and what the access plane forwards to the agent
layer. They are deliberately separate from the *domain* types in
:mod:`app.auth` — wire models can evolve for API-versioning reasons without
disturbing internal identity types, and vice versa.

Several models (:class:`ToolCall`, :class:`Evidence`) are **placeholders**:
they reserve a stable shape for agentic features owned by later layers so the
response envelope never needs a breaking change once those layers light up.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------- #
# Shared primitives
# --------------------------------------------------------------------------- #
def _new_id(prefix: str) -> str:
    """Generate a prefixed, sortable-ish unique id (e.g. ``msg_<uuid4>``)."""
    return f"{prefix}_{uuid.uuid4().hex}"


class Role(str, enum.Enum):
    """Authoring role of a conversation message (OpenAI/Anthropic-compatible)."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class Metadata(BaseModel):
    """Open-ended, forward-compatible metadata bag.

    Used to carry client hints (locale, channel, experiment flags) and, later,
    agent telemetry — without versioning the envelope each time a key is added.
    """

    model_config = ConfigDict(extra="allow")

    client: str | None = Field(default=None, description="Calling client id.")
    locale: str | None = Field(default=None)
    tags: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Conversation primitives
# --------------------------------------------------------------------------- #
class ConversationMessage(BaseModel):
    """A single turn in a conversation."""

    id: str = Field(default_factory=lambda: _new_id("msg"))
    role: Role
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Metadata | None = None


class ConversationContext(BaseModel):
    """The rolling context handed to the agent layer for a turn.

    The access plane assembles this (session id + prior messages) and forwards
    it; it does not interpret or summarize the contents — that is the agent's
    job. Kept explicit so the agent boundary is a plain data contract.
    """

    session_id: str
    messages: list[ConversationMessage] = Field(default_factory=list)
    metadata: Metadata | None = None


# --------------------------------------------------------------------------- #
# Placeholder agentic types (shape reserved; populated by later layers)
# --------------------------------------------------------------------------- #
class ToolCall(BaseModel):
    """Placeholder for a tool/function invocation made by the agent.

    Reserved so streaming and final responses can surface agent actions once the
    tool-calling layer exists. Not produced by this layer.
    """

    id: str = Field(default_factory=lambda: _new_id("tool"))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str = Field(default="pending")


class Evidence(BaseModel):
    """Placeholder for a retrieval citation backing an answer.

    Reserved for the retrieval layer (HNSW/vector search). Not produced here.
    """

    id: str = Field(default_factory=lambda: _new_id("ev"))
    source: str
    snippet: str | None = None
    score: float | None = None
    metadata: Metadata | None = None


# --------------------------------------------------------------------------- #
# User / Session wire models
# --------------------------------------------------------------------------- #
class User(BaseModel):
    """Public representation of the authenticated user (no secrets)."""

    subject: str
    email: str | None = None
    display_name: str | None = None
    roles: list[str] = Field(default_factory=list)


class Session(BaseModel):
    """Public representation of a session."""

    session_id: str
    subject: str
    created_at: datetime
    last_active_at: datetime


# --------------------------------------------------------------------------- #
# Request / Response envelopes
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    """Inbound chat request. Validated at the route boundary."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=32_000, description="User input.")
    session_id: str | None = Field(
        default=None,
        description="Existing session to continue; a new one is created if omitted.",
    )
    stream: bool = Field(
        default=False, description="Hint for clients; streaming uses the WS endpoint."
    )
    metadata: Metadata | None = None


class ChatResponse(BaseModel):
    """Outbound chat response envelope.

    The ``tool_calls`` and ``evidence`` fields are always present (possibly
    empty) so clients can rely on a stable schema before/after the agent layer
    starts populating them.
    """

    message: ConversationMessage
    session_id: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: Metadata | None = None


class StreamChunk(BaseModel):
    """A single frame sent over the WebSocket streaming endpoint."""

    type: str = Field(description="'token' | 'tool_call' | 'evidence' | 'done' | 'error'")
    session_id: str
    delta: str | None = None
    tool_call: ToolCall | None = None
    evidence: Evidence | None = None
    error: "ErrorResponse | None" = None


# --------------------------------------------------------------------------- #
# Operational models
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    """Response for ``GET /health``."""

    status: str = Field(default="ok")
    environment: str
    uptime_seconds: float


class VersionResponse(BaseModel):
    """Response for ``GET /version``."""

    name: str
    version: str
    environment: str


class ErrorResponse(BaseModel):
    """Uniform error envelope returned by the exception middleware."""

    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human-readable description.")
    request_id: str | None = Field(default=None)
    details: dict[str, Any] | None = None


# Resolve forward reference in StreamChunk.
StreamChunk.model_rebuild()
