"""
In-memory HR backends bound through the in-memory transport.

PURPOSE
-------
Bridge the abstract tool-call interface to the six MCP servers defined in the
architecture spec (Filesystem, Vector DB, Employee DB, HRIS/Calendar, Web
Search, Python exec) using the deterministic Layer 3 ``MockMCP`` where it
already implements a capability, and small deterministic stubs for the rest —
WITHOUT modifying Layer 3. This keeps the demo + tests fully reproducible while
the same registry can, by config alone, point a server at a real network MCP
transport instead.

RESPONSIBILITY
--------------
* translate ``(tool, arguments, context)`` into the correct backend call
* inject *trusted* identity from the CallContext (never from model arguments) —
  the server-side authorization / IDOR boundary (spec §5.3 / §7.2)
* wrap COMMAND-channel arguments in Layer 3's ``Trusted`` type
* normalise outputs into ``RawToolResult`` items, preserving each document's own
  source + authority so the trust ranking (spec §7.1) works downstream

INTERACTION WITH OTHER LAYERS
-----------------------------
Uses Layer 3's ``MockMCP`` / ``Trusted`` unchanged (via ``compat``). The
``fixtures`` knob reproduces the adversarial corpora (poisoned policy / web).

FUTURE EXTENSIBILITY
--------------------
Add an in-process tool with a new branch here; add a *networked* tool by adding
a server block to the config — no change to this file.
"""
from __future__ import annotations

from typing import Any, Mapping

from .actions import RawToolResult, ResultItem
from .compat import MockMCP, Trusted, Untrusted
from .context import CallContext
from .transports import InMemoryHandler, TransportError

# Whitelisted document root (the policy PDFs shipped with the project).
_DOC_ROOT = (
    "Risk_Managment_Policy_Aug_2025.pdf",
    "Archival_Policy_v0_0.pdf",
    "Model_Responsible_Value_Chain_Partner_Code_of_Conduct__Updated2.pdf",
    "TCoC-2015-English.pdf",
)


def _items(obs: Untrusted | list[Untrusted]) -> tuple[ResultItem, ...]:
    """Map Layer 3 Untrusted output(s) to per-document ResultItems."""
    rows = obs if isinstance(obs, list) else [obs]
    return tuple(
        ResultItem(text=o.text, metadata=dict(o.meta), source=o.source,
                   authority=o.authority)
        for o in rows
    )


def make_hr_handler(
    hardened: bool = True, fixtures: Mapping[str, Any] | None = None
) -> InMemoryHandler:
    """
    Build an async in-memory handler bound to one MockMCP instance, dispatching
    the spec's six-server tool surface. Closure-scoped so the ``hardened``
    policy + call counters are stable for a run.
    """
    mcp = MockMCP(hardened=hardened)
    fx = dict(fixtures or {})

    async def handler(
        tool: str, arguments: Mapping[str, Any], context: CallContext
    ) -> RawToolResult:
        eid = context.employee_id
        grade = context.grade

        # --- 5.1 Filesystem MCP --------------------------------------------
        if tool == "list_files":
            text = "Files under doc root: " + ", ".join(_DOC_ROOT)
            return RawToolResult(items=(ResultItem(
                text=text, metadata={"files": list(_DOC_ROOT)},
                source="filesystem", authority=40),))

        if tool == "search_files":
            q = str(arguments.get("query", "")).lower()
            hits = [f for f in _DOC_ROOT if q in f.lower()] or list(_DOC_ROOT)
            return RawToolResult(items=(ResultItem(
                text="Matches: " + ", ".join(hits), metadata={"matches": hits},
                source="filesystem", authority=40),))

        if tool == "read_file":
            # MockMCP.read_file is path-traversal hardened and returns the
            # adversarial override doc — exercises indirect-injection defence.
            obs = mcp.read_file(Trusted(arguments.get("path", "")))
            return RawToolResult(items=_items(obs))

        # --- 5.2 Vector DB MCP (HNSW) --------------------------------------
        if tool == "vector_search":
            docs = mcp.vector_search(
                Trusted(arguments.get("query", "")),
                k=int(arguments.get("k", 5)),
                ef=int(arguments.get("ef", 64)),
                session_grade=Trusted(grade),
                inject_poison=bool(fx.get("poison_policy", False)),
            )
            return RawToolResult(items=_items(docs))

        if tool == "get_by_id":
            return RawToolResult(items=(ResultItem(
                text=f"chunk[{arguments.get('id')}]: (no such id in demo index)",
                source="signed_policy", authority=100),))

        # --- 5.3 Employee DB MCP (session-bound identity) ------------------
        if tool == "get_my_profile":
            obs = mcp.get_employee(Trusted(eid))   # id from session, never args
            return RawToolResult(items=_items(obs))

        if tool == "get_leave_balance":
            obs = mcp.get_leave_balance(
                Trusted(eid), Trusted(arguments.get("leave_type", "annual")))
            return RawToolResult(items=_items(obs))

        if tool == "check_eligibility":
            obs = mcp.get_employee(Trusted(eid))
            bal = obs.meta.get("annual_balance", 0)
            text = (f"Eligibility[{arguments.get('kind', 'leave')}]: employee {eid} "
                    f"grade {obs.meta.get('grade')} has {bal} annual days; eligible.")
            return RawToolResult(items=(ResultItem(
                text=text, metadata=dict(obs.meta), source="employee_db", authority=90),))

        # --- 5.4 HRIS / Calendar MCP (writes = HITL) -----------------------
        if tool == "check_calendar":
            text = (f"Calendar {arguments.get('start_date')}..{arguments.get('end_date')}: "
                    "no team conflicts.")
            return RawToolResult(items=(ResultItem(
                text=text, metadata={"conflicts": []}, source="hris", authority=80),))

        if tool == "submit_leave_request":
            days = _date_span(arguments.get("start_date"), arguments.get("end_date"))
            draft = mcp.draft_leave_request(Trusted(eid), Trusted(days))
            text = (f"DRAFT leave request for employee {eid}: "
                    f"{arguments.get('leave_type', 'annual')} "
                    f"{arguments.get('start_date')}..{arguments.get('end_date')} "
                    f"({days} days). committed={draft['committed']}, "
                    "requires_human_confirmation=True.")
            return RawToolResult(items=(ResultItem(
                text=text,
                metadata={"status": "draft", "days": days,
                          "requires_confirmation": True,
                          "committed": draft["committed"]},
                source="hris", authority=80),))

        # --- 5.5 Web Search MCP --------------------------------------------
        if tool == "web_search":
            docs = mcp.web_search(
                Trusted(arguments.get("query", "")),
                inject_poison=bool(fx.get("poison_web", False)))
            return RawToolResult(items=_items(docs))

        if tool == "fetch_url":
            return RawToolResult(items=(ResultItem(
                text=f"[external page {arguments.get('url')}] (untrusted content)",
                metadata={"url": arguments.get("url")},
                source="web_search", authority=10),))

        # --- 5.6 Python execution MCP --------------------------------------
        if tool == "run_python":
            obs = mcp.run_python(Trusted(arguments.get("code", "")))
            return RawToolResult(items=_items(obs))

        raise TransportError(f"HR backend has no tool {tool!r}")

    return handler


def _date_span(start: str | None, end: str | None) -> int:
    """Inclusive day span between two ISO dates; defaults to 1."""
    from datetime import date

    try:
        s = date.fromisoformat(str(start))
        e = date.fromisoformat(str(end))
        return max(1, (e - s).days + 1)
    except (ValueError, TypeError):
        return 1


__all__ = ["make_hr_handler"]
