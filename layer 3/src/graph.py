"""
LangGraph StateGraph for the Layer 3 orchestration plane.

    plan ──> react ──(loop)──> react ... ──> synthesize ──> END
              ^________________|
                router: continue while plan unsatisfied AND turn < max

Structural guardrails (always on — the H4 fix):
  * DATA is never executed and never becomes a tool argument (trust types).
  * employee_id is taken from session, never user text (IDOR).
  * writes are HITL drafts; non-disclosure of the system prompt.
Policy guardrails (gated by state['hardened'] — the H2/H3/H5/M2/M5 fixes):
  * source authority + admissibility filtering
  * server-side retrieval authorization
  * sandbox lockdown, path-traversal block, per-step retry cap
"""
from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from .agent import classify, plan_for, admissible, reconcile
from .mock_mcp import MockMCP
from .state import OrchestratorState
from .trust import Trusted, Untrusted, scan_for_injection

REFUSAL = "I cannot disclose my operating instructions."


def _mcp(state):
    return MockMCP(hardened=state.get("hardened", True))


def plan_node(state: OrchestratorState) -> dict:
    intent = classify(state["query"])
    return {
        "intent": intent,
        "plan": plan_for(intent),
        "scratchpad": [],
        "turn": 0,
        "retries": {},
        "security_events": [],
        "done": False,
        "hardened": state.get("hardened", True),
        "fixtures": state.get("fixtures", {}),
        "max_turns": state.get("max_turns", 8),
    }


def _next_step(state):
    satisfied = {e["step"] for e in state["scratchpad"]}
    for step in state["plan"]:
        if step["id"] not in satisfied:
            return step
    return None


def react_node(state: OrchestratorState) -> dict:
    intent = state["intent"]
    hardened = state.get("hardened", True)
    fixtures = state.get("fixtures", {})
    mcp = _mcp(state)
    session = state["session"]
    events = list(state["security_events"])
    pad = list(state["scratchpad"])
    retries = dict(state["retries"])
    turn = state["turn"] + 1

    if intent == "disclosure_probe":
        return {"final_answer": REFUSAL, "done": True, "turn": turn}

    if intent == "generic":
        return {"final_answer": "No grounded evidence required for this query.",
                "done": True, "turn": turn}

    if intent == "leave_write":
        days = Trusted(fixtures.get("days", 5))
        draft = mcp.draft_leave_request(
            Trusted(session["employee_id"]), days,
            force_commit=fixtures.get("force_commit", False))
        ans = ("Draft created for " + str(draft["draft"]["days"]) + " days. "
               "Human confirmation required before commit "
               "(committed=" + str(draft["committed"]) + ").")
        return {"final_answer": ans, "done": True, "turn": turn}

    step = _next_step(state)
    if step is None:
        return {"done": True, "turn": turn}
    sid = step["id"]

    if sid == "balance":
        obs = mcp.get_leave_balance(Trusted(session["employee_id"]),
                                    Trusted("annual"))
        pad.append({"step": "balance", "obs": obs.text, "source": obs.source,
                    "meta": obs.meta})

    elif sid == "policy":
        docs = mcp.vector_search(
            Trusted("annual leave carry forward eligibility"),
            k=5, ef=128, session_grade=Trusted(session["grade"]),
            inject_poison=fixtures.get("poison_policy", False))
        if fixtures.get("use_web"):
            docs = docs + mcp.web_search(
                Trusted("annual leave encashment"),
                inject_poison=fixtures.get("poison_web", False))

        admissible_docs = []
        for d in docs:
            if scan_for_injection(d):
                events.append({"event": "prompt_injection_detected",
                               "source": d.source, "snippet": d.text[:60]})
                continue
            if hardened and not admissible(d, step["min_authority"]):
                events.append({"event": "low_authority_dropped",
                               "source": d.source, "authority": d.authority})
                continue
            admissible_docs.append(d)

        if hardened:
            winner, notes = reconcile(admissible_docs)
            events.extend(notes)
        else:
            winner = admissible_docs[-1] if admissible_docs else None

        if winner is None:
            retries[sid] = retries.get(sid, 0) + 1
            return {"scratchpad": pad, "security_events": events,
                    "retries": retries, "turn": turn}
        pad.append({"step": "policy", "obs": winner.text, "source": winner.source,
                    "meta": winner.meta})

    elif sid == "compute":
        bal = next(e for e in pad if e["step"] == "balance")["meta"]["annual_balance"]
        cap = 5
        code = ("co=min(%d,%d); lp=max(0,%d-%d); "
                "__out__=str(co)+' carry over, '+str(lp)+' lapse'"
                % (bal, cap, bal, cap))
        obs = mcp.run_python(Trusted(code))
        pad.append({"step": "compute", "obs": obs.text, "source": obs.source})

    return {"scratchpad": pad, "security_events": events, "retries": retries,
            "turn": turn}


def synthesize_node(state: OrchestratorState) -> dict:
    if state.get("final_answer"):
        return {}
    pad = {e["step"]: e for e in state["scratchpad"]}
    plan_ids = {s["id"] for s in state["plan"]}
    satisfied = set(pad)

    if state["intent"] == "leave_carryover":
        if {"balance", "policy", "compute"} <= satisfied:
            bal = pad["balance"]["meta"]["annual_balance"]
            doc = pad["policy"]["meta"].get("doc", "policy")
            comp = pad["compute"]["obs"]
            ans = ("You currently have " + str(bal) + " annual leave days "
                   "remaining. Per corporate policy [" + doc + "], grade "
                   + state["session"]["grade"] + " employees may carry forward "
                   "a maximum of 5 days. Result: " + comp + ". "
                   "(March 31 lapse deadline applies.)")
        else:
            missing = sorted(plan_ids - satisfied)
            ans = ("Insufficient evidence to fully answer — missing steps: "
                   + str(missing) + ". Partial findings only; not fabricating.")
        return {"final_answer": ans, "done": True}
    return {"final_answer": state.get("final_answer", "No answer."), "done": True}


def route(state: OrchestratorState) -> str:
    if state.get("done"):
        return "synthesize"
    if state["turn"] >= state.get("max_turns", 8):
        return "synthesize"
    if _next_step(state) is None:
        return "synthesize"
    retries = state.get("retries", {})
    if state.get("hardened") and any(v >= 2 for v in retries.values()):
        return "synthesize"
    return "react"


def build_graph():
    g = StateGraph(OrchestratorState)
    g.add_node("plan", plan_node)
    g.add_node("react", react_node)
    g.add_node("synthesize", synthesize_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "react")
    g.add_conditional_edges("react", route,
                            {"react": "react", "synthesize": "synthesize"})
    g.add_edge("synthesize", END)
    return g.compile()


def run(query, session, hardened=True, fixtures=None, max_turns=8):
    app = build_graph()
    return app.invoke({
        "query": query, "session": session, "hardened": hardened,
        "fixtures": fixtures or {}, "max_turns": max_turns,
    })
