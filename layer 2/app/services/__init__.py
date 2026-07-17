"""Service interfaces and placeholder implementations for the access plane.

Every service here is defined **interface-first** (a :class:`typing.Protocol`)
and accompanied by a deliberately minimal implementation. Routes depend on the
*interface*, never the concrete class, so later layers can drop in real
implementations (LangGraph-backed agent, OIDC auth, Redis-backed sessions)
purely through dependency injection.
"""
