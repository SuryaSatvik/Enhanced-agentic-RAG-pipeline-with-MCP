"""Gateway & Security Plane.

This package is **Layer 2** of the Agentic RAG architecture: the security
gateway that sits between the Client & Access Plane (Layer 1, :mod:`app`) and
the future Agent Orchestration Plane (reached today through the
:class:`~app.services.agent_service.AgentService` seam).

Its single architectural job is to be the **first line of defence**: every
inbound chat turn is screened *before* any model call could ever happen, and
every security-relevant decision is recorded. Concretely this layer owns four
ingress controls:

* **Rate limiting** (:mod:`app.security.ratelimit`) — bound how often a
  principal may invoke the agent.
* **Input firewall** (:mod:`app.security.firewall`) — classify the user
  instruction for prompt-injection / abuse and attach a verdict.
* **Redaction** (:mod:`app.security.redaction`) — keep secrets and PII out of
  logs and audit records.
* **Audit** (:mod:`app.security.audit`) — emit a structured, tamper-evident
  trail of who asked what and what the gateway decided.

The :class:`~app.security.gateway.SecurityGateway` composes these into one
decision per request.

**Boundaries this layer must respect (see the design doc):**

* It never reasons, retrieves, plans, or calls tools — that is downstream work
  behind the ``AgentService`` seam, untouched by this layer.
* It never performs authentication itself; it *consumes* the
  :class:`~app.auth.AuthContext` that Layer 1 already resolved.
* Everything is expressed behind a Protocol with an injected default
  implementation, so a real IdP, Redis limiter, or ML classifier can be swapped
  in later via dependency injection without changing routes.
"""

from __future__ import annotations

__all__ = [
    "types",
    "redaction",
    "audit",
    "ratelimit",
    "firewall",
    "llm",
    "gateway",
]
