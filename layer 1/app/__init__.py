"""Client & Access Plane.

This package is **Layer 1** of the Agentic RAG architecture: the only layer
permitted to face the outside world. Its sole responsibilities are:

* expose transport-level APIs (HTTP + WebSocket) and the Streamlit UI,
* authenticate callers and build a per-request :class:`~app.auth.AuthContext`,
* create and maintain user :class:`~app.auth.SessionContext` objects,
* forward fully-validated requests to an :class:`~app.services.agent_service.AgentService`
  interface that *later* layers will implement.

It deliberately contains **no** business logic: no retrieval, no planning, no
LangGraph, no Claude prompts, no database or MCP access. Those concerns live
behind the ``AgentService`` boundary and are owned by downstream layers.

Keeping this contract strict is what lets the rest of the system be swapped,
scaled, or rewritten without touching the access plane.
"""

from __future__ import annotations

__all__ = ["__version__"]

# Single source of truth for the application version. Surfaced by ``GET /version``
# and the OpenAPI schema. Bump on every release of the access plane.
__version__ = "0.1.0"
