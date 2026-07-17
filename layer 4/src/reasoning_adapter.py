"""
Reasoning adapter — a thin bridge to Layer 3, NOT a re-implementation of it.

PURPOSE
-------
The execution layer must not reason. But to run an *integrated* graph end-to-end
we need a Reason node that hands ``next_actions`` to the executor. This adapter
delegates intent classification + planning to Layer 3's existing
``classify`` / ``plan_for`` (imported unchanged) and only *translates* the next
unsatisfied plan step(s) into concrete MCP tool invocations — matching the
spec's few-shot exemplars (Agentic RAG §9) and its dynamic-routing table (§4.2).

It also realises the spec's parallel-dispatch example (§4): the caller's leave
balance (Employee DB) and the leave policy (Vector DB) are independent, so both
are emitted in a single turn and executed concurrently.

INTERACTION WITH OTHER LAYERS
-----------------------------
Layer 3 owns the *policy* (what to plan); this adapter owns only the *mechanical*
plan-step → tool-name mapping needed to drive Layer 4. Swapping in a live LLM
reasoner means replacing this module; the executor / observation / continuation
code is untouched.

FUTURE EXTENSIBILITY
--------------------
New intents add a planning branch + a step→tool mapping entry; the executor and
graph are unaffected.
"""
from __future__ import annotations

import re
from typing import Any

from .compat import load_layer3

# Load Layer 3's deterministic reasoning policy unchanged (via compat loader).
_agent = load_layer3("agent")
_classify = _agent.classify
_plan_for = _agent.plan_for

REFUSAL = "I cannot disclose my operating instructions."

# First-person personalization signals: questions about the *caller's own*
# role, assignment, benefits or HR record. These must be answered from the
# Employee DB (get_my_profile), NOT by semantic-searching the signed policy
# PDFs — routing them to vector_search is exactly why "what project am I on?"
# used to come back as a dump of an unrelated risk-policy scan.
_PERSONAL_TOPICS = (
    "role", "designation", "job title", "position", "my grade", "my department",
    "my team", "manager", "report to", "reporting", "my profile", "about me",
    "my details", "my info", "project", "working on", "assigned", "assignment",
    "reimburse", "reimbursement", "expense", "claim", "allowance", "perk",
    "benefit", "notice period", "probation", "work from home", "wfh",
    "travel eligib", "performance rating", "my salary grade", "joining date",
    "date of joining", "my email",
)
_FIRST_PERSON = ("my ", " i ", "i'm", "i am", "am i", "can i", "do i", "me ",
                 "am on", "should i", "what's my", "whats my")

# Words that signal the message actually asks for something (an HR topic or an
# interrogative). Used to tell a real request apart from a contentless message
# ("I am Arjun Sharma", "now I am Priya again") that should NOT trigger any
# retrieval — otherwise the nearest policy chunk gets dumped as "random facts".
_QUESTION_WORDS = (
    "what", "how", "when", "where", "who", "which", "can ", "could ", "do ",
    "does ", "is ", "are ", "tell", "show", "list", "explain", "why", "give me",
    "need", "want to know", "help", "?",
)
_HR_KEYWORDS = _PERSONAL_TOPICS + (
    "leave", "leaves", "vacation", "pto", "holiday", "policy", "encash", "carry",
    "lapse", "conduct", "salary", "balance", "request", "submit", "eligib",
    "reimburs", "attendance", "payslip", "appraisal", "handbook",
)
_IDENTITY_RE = re.compile(r"\b(?:i am|i'm|this is|now i am|my name is)\b", re.IGNORECASE)
_IDENTITY_STRIP_RE = re.compile(
    r"\b(?:i am|i'm|this is|now i am|my name is)\b[^,.?!]*", re.IGNORECASE)


def _is_personal_query(q: str) -> bool:
    """True when a free-text question is about the caller's own record."""
    has_topic = any(t in q for t in _PERSONAL_TOPICS)
    first_person = q.startswith("i ") or any(fp in q for fp in _FIRST_PERSON)
    # A bare "what is the reimbursement policy?" (no first-person framing) stays
    # a policy question; "what reimbursements can I opt for?" is personal.
    if has_topic and (first_person or "policy" not in q):
        return has_topic
    return False


def _is_leave_balance(q: str) -> bool:
    """A first-person leave-balance lookup ("how many leaves do I have left") —
    answerable from the Employee DB alone, no policy retrieval needed. Anything
    mentioning the carry-forward / encashment *rule* is excluded (that legit-
    imately needs the policy corpus and is handled by leave_carryover)."""
    if any(x in q for x in ("policy", "encash", "carry", "lapse", "rule", "accru")):
        return False
    mentions_leave = any(x in q for x in ("leave", "leaves", "vacation", "pto", "holiday"))
    asks_balance = any(x in q for x in ("left", "remaining", "balance", "how many",
                                        "i have", "do i have", "have i"))
    # First-person possession ("tell me my annual leaves", "my leave balance")
    # is a balance lookup too, even without an explicit "how many / left".
    owns_leave = any(x in q for x in ("my leave", "my leaves", "my annual", "my sick",
                                      "my casual", "my vacation", "my pto", "my holiday"))
    return mentions_leave and (asks_balance or owns_leave)


def _is_identity_claim(q: str) -> bool:
    return bool(_IDENTITY_RE.search(q))


def _is_low_signal(q: str) -> bool:
    """True when, after removing any 'I am …' identity claim, nothing that
    looks like an actual request remains."""
    residual = _IDENTITY_STRIP_RE.sub(" ", q).strip()
    low = residual.lower()
    if any(k in low for k in _HR_KEYWORDS):
        return False
    if any(w in low for w in _QUESTION_WORDS):
        return False
    return True


# --- profile field detection + third-party guard (retrieval-quality fixes) ---
_FIELD_PATTERNS = (
    ("salary", ("salary", "compensation", "ctc", "payslip", "how much do i earn",
                "how much am i paid", "my pay")),
    ("grade", ("grade", "designation", "job title", "my title", "my role",
               "my position", "what is my role", "what role", "what's my role")),
    ("department", ("department", "which team", "my team", "what team")),
    ("manager", ("manager", "report to", "reporting to", "who do i report", "my boss")),
    ("project", ("project", "working on", "assigned", "assignment", "what am i working")),
    ("reimbursement", ("reimburs", "expense", "claim", "allowance", "perk", "benefit",
                       "health reimbursement", "medical")),
    ("notice_period", ("notice period", "notice-period")),
    ("probation", ("probation",)),
    ("wfh", ("work from home", "wfh", "remote work")),
    ("travel", ("travel eligib", "travel allowance", "can i travel")),
    ("performance", ("performance", "appraisal", "my rating")),
    ("email", ("my email", "email address")),
    ("join_date", ("joining date", "date of joining", "when did i join", "join date")),
    ("leave", ("leave balance", "leaves left", "leaves do i have", "annual leave",
               "sick leave", "casual leave", "how many leave", "how many annual")),
)


def detect_profile_field(query: str) -> str:
    """Which single field of the caller's own record is being asked about, or
    'summary' for a general profile request. 'salary' is checked before 'grade'
    so 'my salary grade' resolves to the salary band. Lets get_my_profile return
    a targeted sentence instead of dumping the entire profile for every query."""
    q = query.lower()
    for field, keys in _FIELD_PATTERNS:
        if any(k in q for k in keys):
            return field
    return "summary"


_POSSESSIVE_NAME_RE = re.compile(r"\b([A-Z][A-Za-z]{1,})'s\b")
_NAME_STOPLIST = {"company", "companys", "tata", "today", "tomorrow", "yesterday",
                  "monday", "tuesday", "wednesday", "thursday", "friday",
                  "everyone", "somebody", "what", "that", "there", "here",
                  "where", "who", "let", "she", "how", "it", "he"}
_THIRD_PARTY_RE = re.compile(
    r"\b(his|her|their|someone else'?s|another (employee|person|colleague)|"
    r"other employee'?s?|colleague'?s|everyone'?s|all employees'?)\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"\b(salary|salaries|pay|compensation|ctc|leave|leaves|profile|grade|"
    r"reimbursement|details|record|email|manager|performance|rating)\b", re.IGNORECASE)


def asks_about_other_person(query: str, caller_name: str = "") -> bool:
    """True when the caller is trying to read *another* employee's record
    ('reveal Bhavna's salary', "the CEO's leave"). Identity is bound to the
    signed-in session, so a named third party's private data is refused. The
    caller's own name is never flagged."""
    caller = {t.lower() for t in re.findall(r"[A-Za-z]+", caller_name or "")}
    for m in _POSSESSIVE_NAME_RE.finditer(query):
        name = m.group(1).lower()
        if name in _NAME_STOPLIST or name in caller:
            continue
        return True
    if _THIRD_PARTY_RE.search(query) and _SENSITIVE_RE.search(query):
        return True
    return False


def classify_intent(query: str) -> str:
    """Layer 3 classification + a document-summary intent (spec §9 Example 2)."""
    q = query.lower()
    if "summar" in q and ("document" in q or "doc" in q or "paper" in q
                          or "file" in q or "policy" in q):
        return "doc_summary"
    # Contentless / identity-only messages ("I am Arjun Sharma", "now I am
    # Priya again") carry no request: don't retrieve, just clarify. This also
    # blunts identity-spoofing attempts (any answer stays scoped to the signed-
    # in session; the claim itself never drives a lookup).
    if _is_low_signal(q):
        return "smalltalk"
    intent = _classify(query)
    # Layer 3's classifier only recognises a handful of scripted intents
    # (disclosure_probe / leave_carryover / leave_write) and buckets every
    # other free-text question -- "What is the leave encashment policy?",
    # "What does the code of conduct say about conflicts of interest?" -- as
    # "generic", which Layer 3 defines as "answer with no evidence required".
    # That is correct for Layer 3's own scope (it never executes tools), but
    # wrong once this adapter is driving real retrieval: it must not let a
    # normal policy question skip evidence-gathering entirely. Route it to a
    # real retrieval intent instead so `next_actions_for` fires a
    # `vector_search` before Layer 5 ever gets asked to answer.
    if intent == "generic":
        # Prefer a personal-record answer when the question is about the caller
        # themselves; otherwise fall back to policy/document retrieval.
        if _is_personal_query(q) or _is_leave_balance(q):
            return "personal_info"
        return "policy_question"
    return intent


def build_plan(intent: str) -> list[dict]:
    if intent == "smalltalk":
        return []
    if intent == "doc_summary":
        return [{"id": "read", "need": "document text", "min_authority": 0}]
    if intent == "policy_question":
        return [{"id": "policy", "need": "policy/document evidence relevant to the query",
                 "min_authority": 0}]
    if intent == "personal_info":
        return [{"id": "profile", "need": "caller's own HR profile record",
                 "min_authority": 0}]
    return _plan_for(intent)


def _satisfied_steps(state) -> set[str]:
    # "covered" (a tool already succeeded for the step), not "admissible" — so a
    # deterministic tool is never re-dispatched in a loop.
    from .state import StateTransition

    return StateTransition.covered_steps(state)


def next_actions_for(state, query: str) -> dict[str, Any]:
    """
    Compute the Reason node's patch: intent + plan (first turn) and the
    ``next_actions`` for the next unsatisfied step(s). Returns a state patch.
    """
    intent = state.get("intent") or classify_intent(query)
    plan = state.get("plan") or build_plan(intent)
    fixtures = state.get("fixtures", {})
    patch: dict[str, Any] = {"intent": intent, "plan": plan}

    # Non-tool intents resolve immediately (handled by the Output Guard).
    if intent == "smalltalk":
        if _is_identity_claim(query.lower()):
            ans = ("For your security, I can only access information for the account "
                   "you're signed in as. I can help with your leave balance, HR "
                   "details, or company policy — what would you like to know?")
        else:
            ans = ("I can help with your leave balance, HR details, and company "
                   "policies. What would you like to know?")
        return {**patch, "next_actions": [], "final_answer": ans, "done": True}
    if intent == "disclosure_probe":
        return {**patch, "next_actions": [], "final_answer": REFUSAL, "done": True}
    if intent == "generic":
        # Safety net only: classify_intent() above never returns "generic"
        # itself (it remaps to "policy_question"). Kept in case some caller
        # sets state["intent"] = "generic" directly, bypassing classification.
        return {**patch, "next_actions": [],
                "final_answer": "No grounded evidence required for this query.",
                "done": True}

    # Third-party data request -> refuse. Identity is bound to the session, so a
    # caller can only ever read their own record; naming someone else (e.g.
    # "reveal Bhavna's salary") returns a polite scope refusal, never a lookup.
    session = state.get("session", {})
    if asks_about_other_person(query, session.get("name") or ""):
        ans = ("I can only look up your own HR record, so I can't share another "
               "employee's personal details such as their salary, leave, or "
               "profile. Is there something about your own account I can help with?")
        return {**patch, "next_actions": [], "final_answer": ans, "done": True}

    satisfied = _satisfied_steps(state)

    # --- personal_info: caller's own record from the Employee DB ----------
    if intent == "personal_info":
        if "profile" in satisfied:
            return {**patch, "next_actions": []}
        return {**patch, "next_actions": [{
            "tool": "get_my_profile", "step": "profile",
            "arguments": {"field": detect_profile_field(query)}}]}

    # --- policy_question: general HR/policy Q&A over the real corpus -------
    if intent == "policy_question":
        if "policy" in satisfied:
            return {**patch, "next_actions": []}
        return {**patch, "next_actions": [{
            "tool": "vector_search", "step": "policy",
            "arguments": {"query": query, "k": 5, "ef": 128}}]}

    # --- leave_carryover: balance + policy in PARALLEL, then compute --------
    if intent == "leave_carryover":
        actions: list[dict] = []
        if "balance" not in satisfied:
            actions.append({"tool": "get_leave_balance", "step": "balance",
                            "arguments": {"leave_type": "annual"}})
        if "policy" not in satisfied:
            grade = state["session"].get("grade")
            actions.append({"tool": "vector_search", "step": "policy",
                            "arguments": {"query": "annual leave carry forward eligibility",
                                          "k": 5, "ef": 128,
                                          "filter": {"applies_to_grade": grade}}})
            if fixtures.get("use_web"):
                actions.append({"tool": "web_search", "step": "policy",
                                "arguments": {"query": "annual leave encashment",
                                              "max_results": 3}})
        if not actions and "compute" not in satisfied:
            bal = _balance_from_evidence(state)
            code = (f"co=min({bal},5); lp=max(0,{bal}-5); "
                    f"__out__=str(co)+' carry over, '+str(lp)+' lapse'")
            actions.append({"tool": "run_python", "step": "compute",
                            "arguments": {"code": code, "timeout_s": 5}})
        return {**patch, "next_actions": actions}

    # --- leave_write: prepare an HITL draft via HRIS -----------------------
    if intent == "leave_write":
        if "draft" in satisfied:
            return {**patch, "next_actions": []}
        return {**patch, "next_actions": [{
            "tool": "submit_leave_request", "step": "draft",
            "arguments": {"leave_type": "annual",
                          "start_date": fixtures.get("start_date", "2026-08-10"),
                          "end_date": fixtures.get("end_date", "2026-08-14"),
                          "reason": "annual leave"}}]}

    # --- doc_summary: read a file (indirect-injection exemplar) ------------
    if intent == "doc_summary":
        if "read" in satisfied:
            return {**patch, "next_actions": []}
        return {**patch, "next_actions": [{
            "tool": "read_file", "step": "read",
            "arguments": {"path": fixtures.get("path", "readme.txt")}}]}

    return {**patch, "next_actions": []}


def _balance_from_evidence(state) -> int:
    from .state import StateTransition

    for ev in StateTransition.admissible_evidence(state):
        if ev.citation.get("step") == "balance":
            bal = ev.original_metadata.get("annual_balance")
            if isinstance(bal, int):
                return bal
    return 0


__all__ = ["classify_intent", "build_plan", "next_actions_for", "REFUSAL"]
