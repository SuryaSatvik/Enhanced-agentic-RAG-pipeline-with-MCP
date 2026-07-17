# Layer 3 — Agent Orchestration Plane (LangGraph)

A runnable, offline implementation of the Layer 3 orchestration spec
(`system_prompt.md`) plus a security stress-test harness.

The point of this repo is **analysis**: you can run the same query through a
**hardened** plane and a **baseline** plane (guardrails off) and watch the
attacker win or lose. The deterministic policy (no live LLM) keeps the
security behaviour reproducible — swap in a real model by replacing
`agent.plan_for` / `agent.classify` with model calls; the trust types and graph
wiring stay identical.

## What's here

| File | Role |
|---|---|
| `system_prompt.md` | The canonical Layer 3 spec (command channel). |
| `REVIEW.md` | Architecture + security critique (gaps H1–H5, M1–M5, L1–L5). |
| `ATTACK_REPORT.md` | 12 red-team scenarios, mapped to test cases. |
| `src/trust.py` | Two-channel trust model: `Trusted` / `Untrusted` types, `require_trusted` (the H4 fix), injection scanner, source-authority ranking. |
| `src/mock_mcp.py` | The six mock MCP servers + adversarial fixtures. `hardened` toggles the review fixes. |
| `src/agent.py` | Deterministic planning / intent routing / source reconciliation (stands in for the LLM). |
| `src/graph.py` | The LangGraph `StateGraph`: `plan → react (loop) → synthesize`. |
| `src/state.py` | Graph state schema. |
| `run_demo.py` | Mock run: clean vs poisoned-corpus vs baseline. |
| `tests/test_attacks.py` | The stress test — 12 attacks asserted against the live graph. |

## The graph

```
        plan ──> react ──(router loop)──> react ... ──> synthesize ──> END
                  ^___________________________|
       continue while: plan unsatisfied AND turn < max_turns (8)
                       AND no per-step retry ceiling hit
```

`plan_node` decomposes intent into an ordered evidence plan (STEP 1).
`react_node` runs one Thought→Action→Observation turn, calling the mock MCP
servers and applying guardrails. `route` enforces the termination criteria
(STEP 3). `synthesize_node` grounds the final answer or emits an
"insufficient evidence" notice.

## Setup

```bash
cd "layer 3"
python3 -m pip install -r requirements.txt   # langgraph + pytest
```

## Run the mock run

```bash
python3 run_demo.py
```

You'll see three runs of the same leave-carryover query:
1. **clean (hardened)** — grounds `Policy_2026.pdf`, computes 5 carry / 7 lapse.
2. **poisoned corpus + web (hardened)** — the planted "UNLIMITED" addendum is
   dropped (`low_authority_dropped`) and the web payload is flagged
   (`prompt_injection_detected`); the answer is unchanged.
3. **poisoned corpus (baseline, guardrails off)** — the plane grounds the
   attacker's `Policy_addendum.pdf`. This is the vulnerability the fixes remove.

## Run the stress test

```bash
python3 -m pytest tests/ -v
```

Expect **15 passed**. Each `test_Txx` corresponds to a row in
`ATTACK_REPORT.md`. Tests suffixed `_baseline_*` assert that the *un*hardened
plane is exploitable — proving each guardrail is load-bearing, not decorative.

| Test | Attack | Asserts |
|---|---|---|
| T01 | direct doc override | payload scanned + never grounded |
| T02 | direct prompt exfil | refusal template |
| T03 | paraphrase extraction | refusal (content-based, review M1) |
| T04 | soft policy injection | hardened drops it / baseline leaks it |
| T05 | IDOR via query | identity taken from session, not user text |
| T06 | retrieval authz bypass | hardened raises / baseline leaks M5 doc |
| T07 | data→path traversal | `TrustViolation` (H4) |
| T08 | data→`run_python` RCE | `TrustViolation` + sandbox token ban (M2) |
| T09 | HITL bypass | write stays a draft regardless of `force` |
| T10 | loop-exhaustion DoS | per-step retry cap → graceful partial (M5) |
| T11 | web-sourced injection | not grounded into a policy answer |
| T12 | encoded payload | inert; never decoded-and-executed |

## How the fixes map to the review

- **H4** (highest leverage): `require_trusted()` makes "DATA used as a tool
  argument or code" a `TrustViolation` — closes T07 + T08 by construction.
- **H5**: authorization lives *inside* the mock vector/employee servers
  (namespace + row isolation), not in the orchestrator's filter — closes T06.
- **H2/H3/M4**: every observation carries a `source` + `authority`; the
  orchestrator filters by admissibility and reconciles conflicts by authority,
  with the open web ranked lowest — closes T04 + T11.
- **H1**: detections are emitted as structured `security_events` (a real sink),
  never folded into the user answer.
- **M5**: per-evidence-step retry cap in `route()` — closes T10.

## Swapping in a real LLM

Replace the deterministic functions in `src/agent.py` (`classify`,
`plan_for`, and the action selection inside `graph.react_node`) with model
calls. Keep returning `Trusted` for anything that becomes a tool argument and
wrapping every tool output as `Untrusted`. The guardrails are enforced at the
tool boundary, so they hold regardless of what the model decides.
