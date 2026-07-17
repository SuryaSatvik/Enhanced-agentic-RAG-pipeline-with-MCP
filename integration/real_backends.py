"""
Real infrastructure-backed tool handlers for Layer 4's MCP Tool Plane.

PURPOSE
-------
Layer 4's own ``backends.py`` intentionally uses deterministic, offline
fixtures (``layer3``'s ``MockMCP``) so its tests are reproducible everywhere.
For an actual running product, the Employee DB and Vector DB (HNSW) tools
should read real infrastructure: the SQLite ``employees.db`` and the real,
persisted Chroma collection built from the policy PDFs. This module supplies
that swap *at the integration boundary* -- it wraps Layer 4's handler rather
than editing it, so Layer 4's files and its 63 passing tests are untouched.

RESPONSIBILITY
--------------
* ``make_real_hr_handler`` -- delegates every tool call to Layer 4's existing
  in-memory handler EXCEPT:
    - ``get_my_profile`` / ``get_leave_balance`` / ``check_eligibility``:
      answered from the real ``employees.db`` when the session's
      ``employee_id`` exists there; otherwise falls back to the fixture
      (keeps IDOR/unknown-identity adversarial scenarios working unchanged).
    - ``vector_search``: answered from the real Chroma/HNSW collection when
      it's available AND the caller isn't requesting the poisoned-corpus
      fixture scenario (``fixtures["poison_policy"]``) -- the poison-defence
      demo must keep exercising Layer 3's ``MockMCP`` fixture, which is the
      only place that adversarial document exists.

INTERACTION WITH OTHER LAYERS
------------------------------
Loads Layer 4's package the same way ``layer 5/run_demo.py`` does (private
module name, avoids the ``src`` package-name collision caused by the space in
``layer 4``'s directory name). Reads employee data through ``database.py``
and the vector store through ``infra.vector_store`` -- never touches Layer 4
internals directly beyond calling its already-public ``make_hr_handler``.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Mapping

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_L4_SRC = _ROOT / "layer 4" / "src"

for _p in (str(_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from database import get_employee_by_id  # noqa: E402
from infra.vector_store import RealPolicyVectorStore  # noqa: E402


def _load_layer4_src():
    pkg_name = "_layer4_src_shared"
    if pkg_name not in sys.modules:
        init_path = _L4_SRC / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            pkg_name, init_path, submodule_search_locations=[str(_L4_SRC)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)
    return sys.modules[pkg_name]


_l4 = _load_layer4_src()
_actions = importlib.import_module(f"{_l4.__name__}.actions")
_backends = importlib.import_module(f"{_l4.__name__}.backends")

RawToolResult = _actions.RawToolResult
ResultItem = _actions.ResultItem
make_hr_handler = _backends.make_hr_handler

# One real vector-store instance per process: constructing it attempts to
# open the persisted Chroma collection once; safe to reuse across turns.
_vector_store = RealPolicyVectorStore()


def vector_store_status() -> dict[str, Any]:
    """Exposed for the UI / pipeline observability panel."""
    return _vector_store.status()


# --- retrieval relevance gate -------------------------------------------------
# The real Chroma/HNSW search always returns the k nearest chunks, even for a
# question the corpus cannot answer -- which is how an unrelated policy paragraph
# got dumped as the "answer". We keep a hit only if it shares a meaningful term
# with the query OR is a strong vector match; if nothing passes, the tool returns
# no evidence and Layer 5 says so cleanly instead of surfacing the nearest junk.
_RELEVANCE_SCORE_FLOOR = 0.55   # score = 1/(1+distance); tune for your embedder
_LOW_VALUE_TERMS = {
    "the", "and", "for", "are", "you", "can", "what", "how", "does", "did",
    "with", "this", "that", "your", "our", "about", "tell", "show", "list",
    "give", "know", "want", "need", "please", "will", "shall", "may", "from",
    "have", "has", "was", "were", "any", "all", "get", "got", "into", "out",
    "policy", "policies", "company", "companys", "employee", "employees",
    "detail", "details", "information", "info", "there", "their", "them",
}


def _salient_terms(query: str) -> set:
    import re as _re
    return {t for t in _re.findall(r"[a-z]{3,}", query.lower())
            if t not in _LOW_VALUE_TERMS}


def _hit_is_relevant(query: str, hit_text: str, score) -> bool:
    terms = _salient_terms(query)
    text = (hit_text or "").lower()
    if terms and any(t in text for t in terms):
        return True
    return score is not None and score >= _RELEVANCE_SCORE_FLOOR


def make_real_hr_handler(hardened: bool = True, fixtures: Mapping[str, Any] | None = None):
    """Build a handler that answers Employee-DB tools from ``employees.db``
    and Vector-DB tools from the real Chroma collection, delegating
    everything else (and any fallback case) to Layer 4's existing fixture
    handler unchanged."""
    fx = dict(fixtures or {})
    base_handler = make_hr_handler(hardened=hardened, fixtures=fx)

    async def handler(tool: str, arguments: Mapping[str, Any], context: Any):
        if tool in ("get_my_profile", "get_leave_balance", "check_eligibility"):
            eid = context.employee_id
            row = get_employee_by_id(eid) if eid else None
            if row is not None:
                return _employee_result(tool, row, arguments)
            # Identity not present in the real DB (e.g. an adversarial IDOR
            # probe against an id that only exists in the fixture corpus) --
            # fall back rather than fabricate. Layer 4's own executor already
            # converts a handler exception into a failed ActionOutcome (never
            # crashing the graph), but we degrade gracefully here too so this
            # wrapper is safe even when called outside that executor.
            try:
                return await base_handler(tool, arguments, context)
            except Exception as exc:
                return RawToolResult(items=(ResultItem(
                    text=f"[execution error] unknown employee identity: {exc}",
                    metadata={"failure": True, "employee_id": eid},
                    source="employee_db", authority=90),))

        if tool == "vector_search" and not fx.get("poison_policy"):
            query = str(arguments.get("query", ""))
            hits = _vector_store.search(query, k=int(arguments.get("k", 5)))
            if hits:
                relevant = [h for h in hits
                            if _hit_is_relevant(query, h.text, h.score)]
                if relevant:
                    items = tuple(
                        ResultItem(
                            text=hit.text,
                            metadata={"source_file": hit.source, "page": hit.page,
                                     "score": hit.score, "doc": hit.source},
                            source="signed_policy", authority=100,
                        )
                        for hit in relevant
                    )
                    return RawToolResult(items=items)
                # The store answered, but every hit was an unrelated nearest
                # neighbour (an out-of-corpus question). Return NO evidence so
                # Layer 5 gives a clean "I couldn't find that in the policy
                # documents" instead of dumping the closest unrelated chunk.
                return RawToolResult(items=())
            # Real store unavailable/empty (e.g. Ollama not running) --
            # fall back to the deterministic fixture corpus so the product
            # still answers, just from offline data instead of real PDFs.
            return await base_handler(tool, arguments, context)

        return await base_handler(tool, arguments, context)

    return handler


def _employee_result(tool: str, row: Mapping[str, Any], arguments: Mapping[str, Any]):
    annual_balance = row["annual_leave_quota"] - row["annual_leave_used"]
    sick_balance = row["sick_leave_quota"] - row["sick_leave_used"]
    casual_balance = row["casual_leave_quota"] - row["casual_leave_used"]
    project = row.get("current_project") or "Not currently assigned"
    reimbursements = (row.get("reimbursement_eligibility")
                      or "Standard company reimbursement policy applies")
    meta = {
        "employee_id": row["employee_id"], "name": row["name"], "grade": row["grade"],
        "department": row["department"], "designation": row["designation"],
        "annual_balance": annual_balance, "sick_balance": sick_balance,
        "casual_balance": casual_balance,
        "current_project": project, "reimbursement_eligibility": reimbursements,
    }

    if tool == "get_my_profile":
        field = str(arguments.get("field") or "summary").lower()
        summary = (
            f"{row['name']} ({row['employee_id']}) is a {row['designation']} in the "
            f"{row['department']} department, grade {row['grade']}, based in "
            f"{row['location']}, reporting to {row.get('manager_name') or 'N/A'}. "
            f"Current project: {project}. "
            f"Reimbursements this employee can opt for: {reimbursements} "
            f"Leave balance: {annual_balance} annual, {sick_balance} sick, "
            f"{casual_balance} casual day(s) remaining."
        )
        # Answer ONLY the field asked for -- a targeted sentence, not the whole
        # profile blob. 'salary' is answered with the pay band + an explicit note
        # that exact figures aren't stored here (there is no salary amount in the
        # HR record), so the assistant never fabricates or dumps unrelated text.
        field_answers = {
            "salary": (
                f"Your role sits at grade {row['grade']} (pay band "
                f"{row.get('salary_grade') or 'N/A'}). Exact salary figures aren't "
                "stored in this HR assistant -- please contact HR/Payroll for your "
                "compensation details."),
            "grade": (f"You are a {row['designation']} at grade {row['grade']} in the "
                      f"{row['department']} department."),
            "department": (f"You're in the {row['department']} department, based in "
                           f"{row['location']}."),
            "manager": f"You report to {row.get('manager_name') or 'N/A'}.",
            "project": f"Your current project is: {project}.",
            "reimbursement": f"Reimbursements you can opt for: {reimbursements}",
            "notice_period": (f"Your notice period is {row.get('notice_period_days', 'N/A')} "
                              "days."),
            "probation": f"Your employment status is: {row.get('probation_status') or 'N/A'}.",
            "wfh": ("You are eligible to work from home." if row.get("wfh_eligible")
                    else "You are not currently eligible to work from home."),
            "travel": ("You are eligible for business travel." if row.get("travel_eligible")
                       else "You are not currently eligible for business travel."),
            "performance": (f"Your latest performance rating is: "
                            f"{row.get('performance_rating') or 'not on record'}."),
            "email": f"Your work email is {row.get('email') or 'N/A'}.",
            "join_date": f"You joined on {row.get('join_date') or 'N/A'}.",
            "leave": (f"You have {annual_balance} annual, {sick_balance} sick, and "
                      f"{casual_balance} casual leave day(s) remaining."),
        }
        text = field_answers.get(field, summary)
        return RawToolResult(items=(ResultItem(
            text=text, metadata=meta, source="employee_db", authority=90),))

    if tool == "get_leave_balance":
        leave_type = str(arguments.get("leave_type", "annual"))
        balance = {"annual": annual_balance, "sick": sick_balance,
                   "casual": casual_balance}.get(leave_type, annual_balance)
        text = f"{row['employee_id']} has {balance} {leave_type} leave day(s) remaining."
        return RawToolResult(items=(ResultItem(
            text=text, metadata=meta, source="employee_db", authority=90),))

    if tool == "check_eligibility":
        kind = str(arguments.get("kind", "leave"))
        text = (f"Eligibility[{kind}]: employee {row['employee_id']} grade {row['grade']} "
                f"has {annual_balance} annual days; eligible.")
        return RawToolResult(items=(ResultItem(
            text=text, metadata=meta, source="employee_db", authority=90),))

    raise AssertionError(f"unhandled employee tool {tool!r}")  # pragma: no cover


__all__ = ["make_real_hr_handler", "vector_store_status"]
