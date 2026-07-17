# Layer 5 — Response Synthesis & Egress Layer

**Status:** Final layer of the Production-Grade Agentic RAG architecture.
**Answers the question:** *"What can we safely tell the user?"*

Layers 1–4 already exist and are **not modified** by this design. Layer 5 is a
new, independent package (`layer 5/src`) that consumes only the objects Layer 4
produces (`AgentState`, `Evidence`, `ExecutionMetrics`, `Provenance`,
`security_events`) and turns them into a final, user-facing response object.
It performs no planning, no tool execution, and no retrieval. It is a
**terminal transformation + safety gate**, not another reasoning agent.

---

## 1. Architectural Validation

Before adding anything, we confirm the boundary is real and not already
occupied:

- Layer 1 (Input Access Plane): auth, session, request validation. Untouched.
- Layer 2 (Planning): intent, decomposition, task/tool/dependency planning. Untouched.
- Layer 3 (Reasoning & Routing): tool/server/retrieval/memory selection, execution
  graph construction. Untouched.
- Layer 4 (Action Execution & Observation): executes tools/MCP servers, sanitises
  raw output, seals it into immutable `Evidence` (trust level `DATA` or
  `QUARANTINED`, never `COMMAND`), updates `AgentState`. Layer 4's own docstring
  in `graph.py` explicitly marks its `guard_node` as *"a seam for the real
  Layer 5"* and its `_synthesize` helper as a placeholder — confirming no
  later layer already owns response synthesis. Layer 5 does not edit these
  files; it builds a parallel, downstream package that a caller invokes after
  Layer 4's graph finishes (or, optionally, in place of Layer 4's `guard_node`
  by pointing the integration entry point at Layer 5 instead — the file itself
  is never edited).
- No conversation-memory interface exists yet anywhere in the project (checked
  layers 1–4). Layer 5 is the first layer that needs one, so it defines a
  narrow `MemoryInterface` here — this is new capability, not a responsibility
  moved from an earlier layer.

**Conclusion:** the "final decision point before the answer leaves the system"
is genuinely unclaimed. Layer 5 fills exactly that gap.

---

## 2. Component Responsibilities

| Component | File | Responsibility | Explicitly NOT responsible for |
|---|---|---|---|
| `ResponseConfig` | `config.py` | Citation policy, confidence thresholds, security patterns, memory policy — configuration, not code branches | Tool config (that's Layer 4's `LayerConfig`) |
| `EvidenceBridge` | `evidence_bridge.py` | Adapts Layer 4's `AgentState`/`Evidence` into this layer's read-only working view; normalizes/validates MCP provenance | Mutating Layer 4 state; re-executing tools |
| `EvidenceValidator` | `validators.py` | Sufficiency check, provenance verification, conflict detection, malformed-evidence rejection | Deciding *what* to say (that's synthesis) |
| `CitationBuilder` | `citations.py` | Builds, merges, de-duplicates citations; preserves provenance metadata | Ranking evidence trustworthiness (Layer 3/4 already scored `authority`/`confidence`) |
| `ConfidenceEstimator` | `confidence.py` | Aggregate response-level confidence from per-evidence confidence + coverage + conflict signals | Per-evidence confidence (Layer 4 already computed that) |
| `ResponseSynthesizer` | `synthesizer.py` | Assembles the final natural-language answer strictly from admissible evidence; states uncertainty/conflict/partial-failure instead of fabricating | Tool selection, retries, retrieval |
| `EgressGuard` | `security_guard.py` | Final secret/system-prompt/prompt-injection-remnant scan before the response leaves the system | Upstream sanitisation (Layer 4's `ObservationProcessor` already does first-pass sanitisation) |
| `MemoryInterface` / `InMemoryConversationMemory` | `memory.py` | Defined interface for short-term, long-term, and summary memory updates | Direct storage manipulation by other components |
| `ExecutionSummaryBuilder` / `ResponseLogger` | `observability.py` | Execution duration, nodes executed, tool/citation/confidence stats, termination reason — structured, secret-redacted logs | Business logic |
| `ResponseState` / `StateTransition` | `state.py` | Typed graph state for this layer + pure, immutable state-patch builders | Layer 4's `AgentState` (extended, not replaced) |
| `ResponseNodes` | `nodes.py` | The LangGraph node callables (validate → synthesize → cite → score confidence → guard → memory → finalize) | Any node from Layers 1–4 |
| `build_response_graph` / `run` / `arun` | `graph.py` | Compiles + runs this layer's graph, given a Layer-4 `AgentState` as input | Compiling Layer 4's graph |

---

## 3. Internal Workflow

```
Layer 4 AgentState (evidence, execution_history, tool_metrics, security_events,
                     iteration, budgets, session, plan, intent)
        │
        ▼
 ┌───────────────┐
 │   validate    │  sufficiency + provenance + conflict + malformed checks
 └───────────────┘
        │ ValidationReport
        ▼
 ┌───────────────┐
 │  synthesize   │  builds the answer text from admissible evidence only
 └───────────────┘
        │ draft answer + evidence-to-claim map
        ▼
 ┌───────────────┐
 │     cite      │  build/merge/de-duplicate citations from provenance
 └───────────────┘
        │ answer + citations
        ▼
 ┌───────────────┐
 │   confidence  │  aggregate confidence score + rationale
 └───────────────┘
        │
        ▼
 ┌───────────────┐
 │     guard     │  egress scan (secrets / system prompt / injection remnants)
 └───────────────┘
        │ (BLOCK → replace with safe refusal, log security_event)
        ▼
 ┌───────────────┐
 │    memory     │  update short-term/long-term/summary memory via interface
 └───────────────┘
        │
        ▼
 ┌───────────────┐
 │   finalize    │  assemble FinalResponse, execution summary, terminate graph
 └───────────────┘
        │
        ▼
   FinalResponse (returned to caller; graph reaches END)
```

Every node is a pure function of `ResponseState -> dict patch`, following the
same "controlled transition" discipline Layer 4 uses in `state.py`.

---

## 4. State Transitions

`ResponseState` (TypedDict, `total=False`) is a strict superset of the fields
this layer reads from Layer 4's `AgentState` plus the fields it owns:

```
# read-only, copied in from Layer 4 (never mutated)
session, query, intent, plan, evidence, execution_history, tool_metrics,
security_events (upstream), iteration, max_iterations, tokens_used,
token_budget, cost_used, cost_budget, timestamps

# owned by Layer 5
validation_report      # set by validate_node
draft_answer           # set by synthesize_node
citations              # set by cite_node
confidence             # set by confidence_node
confidence_rationale
guard_events           # security events raised in THIS layer
memory_updates         # record of memory operations performed
final_response          # the FinalResponse, set by finalize_node
done
```

Each node returns only the keys it owns — LangGraph merges patches key by key,
exactly like Layer 4. No node ever rewrites `evidence`, `execution_history`,
or any Layer-4-owned key: those are read-only inputs here.

---

## 5. Data Flow

```
AgentState.evidence (Evidence[])
        │  EvidenceBridge.normalize()
        ▼
NormalizedEvidence[] (dedup'd, MCP-provenance-validated, malformed rejected)
        │  EvidenceValidator.validate()
        ▼
ValidationReport (sufficient: bool, conflicts: list, missing_steps: list,
                   rejected: list, provenance_ok: bool)
        │  ResponseSynthesizer.synthesize()
        ▼
(draft_answer: str, claim_evidence_map: dict[claim_id -> [evidence_id]])
        │  CitationBuilder.build()
        ▼
citations: list[Citation]   (merged + deduplicated)
        │  ConfidenceEstimator.estimate()
        ▼
confidence: float, rationale: dict
        │  EgressGuard.scan()
        ▼
(answer: str [possibly replaced], guard_events: list)
        │  MemoryInterface.update(...)
        ▼
memory_updates: list[dict]
        │  finalize
        ▼
FinalResponse
```

---

## 6. Interfaces

```python
class MemoryInterface(Protocol):
    def get_short_term(self, session_id: str) -> list[dict]: ...
    def get_long_term(self, subject_id: str) -> dict: ...
    def append_turn(self, session_id: str, turn: dict) -> None: ...
    def update_summary(self, session_id: str, summary: str) -> None: ...
    def record_execution_summary(self, session_id: str, summary: dict) -> None: ...

class Sanitizer(Protocol):        # re-declared locally; same shape as Layer 4's
    def scan(self, text: str) -> GuardVerdict: ...

class ResponseSynthesizerProtocol(Protocol):
    def synthesize(self, evidence, validation, intent, session) -> SynthesisResult: ...
```

All components are constructed via dependency injection in `graph.py`
(`build_components`), mirroring Layer 4's `build_components` pattern exactly,
so a caller can swap in an LLM-backed synthesizer, a Redis-backed memory, or an
ML-based egress classifier later without touching node wiring.

---

## 7. Design Rationale

- **Template-first synthesis, not a free-form LLM call, by default.** The
  reference `ResponseSynthesizer` builds answers by mapping plan steps to
  admissible evidence (same pattern as Layer 4's `_synthesize` placeholder,
  generalized). This makes the hallucination guarantee *structural*: if there
  is no `Evidence` object backing a sentence, that sentence cannot be produced.
  An LLM-backed synthesizer can be plugged in later (extensibility point) but
  MUST still be constrained to quote/paraphrase only `admissible_evidence` and
  run through the same `EgressGuard` afterward — the guarantee lives at the
  interface boundary, not inside one particular implementation.
- **Read-only relationship to Layer 4 state.** Layer 5 never mutates
  `evidence`, `execution_history`, etc. This keeps the trust boundary
  auditable: everything this layer says can be traced back to an immutable
  `Evidence` object Layer 4 sealed.
- **Citations are derived from `Evidence.citation` + `Evidence.provenance`,
  never re-derived from raw text.** Avoids reintroducing untrusted DATA as if
  it were COMMAND-level fact.
- **Confidence is a second-order aggregate**, not a re-score of individual
  evidence (Layer 4 already computed `Evidence.confidence`). Layer 5 combines
  coverage (fraction of plan steps satisfied), conflict penalties, and
  quarantine ratios — a different, response-level question.
- **Egress guard duplicates (deliberately) some of Layer 4's `guard_node`
  patterns.** Defense in depth: a single regex pass can miss recombination
  effects (e.g., partial secret fragments concatenated across evidence items).
  Running the scan again on the *final assembled text* — not just per-observation
  — closes that gap intentionally.

---

## 8. Trade-offs

| Choice | Benefit | Cost | Mitigation |
|---|---|---|---|
| Template-first synthesis | Structural hallucination resistance | Less fluent than free LLM prose for novel intents | `SynthesisStrategy` is pluggable; unknown intents fall back to a generic evidence-concatenation strategy rather than failing |
| Re-scanning egress text | Catches cross-evidence recombination leaks | Small latency cost, double-scanning already-sanitised text | Regex scan is O(n) and cheap; acceptable for response-time budgets |
| In-memory `MemoryInterface` default | Zero external dependency, fully testable | Not durable across process restarts | Interface-based; swap in Redis/Postgres-backed impl without touching nodes |
| Strict admissible-evidence-only claims | No fabrication, ever | Answer can look terse/uncertain when evidence is sparse | Explicit "insufficient evidence" language is treated as a first-class, correct answer, not a failure |

---

## 9. Failure Scenarios & Handling

| Scenario | Detection | Handling |
|---|---|---|
| No evidence at all | `EvidenceValidator.validate` → `sufficient=False`, `missing_steps=all` | Synthesizer emits an explicit uncertainty statement; `completion_status="insufficient_evidence"` |
| Conflicting evidence (same claim, different values) | `EvidenceValidator._detect_conflicts` groups by citation key + compares content | Synthesizer emits both values with attribution and states the conflict; confidence penalized |
| Partial tool/MCP failure | Evidence items with `confidence == 0.0` / `notes` containing `execution_failure` | Synthesizer treats failed steps as `missing`, not `false`; response reports partial completion |
| Malformed MCP/tool output | `EvidenceBridge.normalize` rejects items that fail structural checks (missing `id`, non-string content, etc.) | Rejected items logged as `warnings`, excluded from synthesis entirely |
| Timeout / budget exhaustion mid-run | Read from `execution_history`/`tool_metrics` (`status in {TIMEOUT, RETRY_EXHAUSTED}`) passed through from Layer 4 | Reported in `execution_summary.failures`; does not block a response — synthesizer still answers from what evidence exists |
| Prompt-injection remnant survives sanitisation | `EgressGuard.scan` re-applies pattern scan + role-token detection on the *final* text | Response replaced with a fixed safe refusal string; `guard_events` records `event="egress_blocked"` |
| Secret/system-prompt leak in synthesized text | Same `EgressGuard` pass | Same as above |
| Empty / whitespace-only final answer | `finalize_node` checks length | Falls back to a canned "unable to produce a response from available evidence" message rather than returning empty string |
| Unexpected exception in any node | Each node wraps its body in try/except, logs via `ResponseLogger.error`, and degrades to a safe partial `FinalResponse` with `completion_status="error"` | Graph never raises past `finalize`; it always reaches `END` |

**Golden rule:** one failing component degrades the response quality/confidence
— it never crashes the graph and never permits fabrication as a substitute for
missing evidence.

---

## 10. Security Considerations

- **Never leak:** system prompts, internal reasoning, developer messages,
  secrets/API keys, hidden tool payloads, raw internal graph state. Enforced by
  `EgressGuard` (pattern-based) applied to the *final* text, plus a hard rule
  that `FinalResponse.to_dict()` (the only externally serialisable view) never
  includes `original_content` from `Evidence`, only `sanitized_content` and
  citation metadata.
- **No re-execution of DATA as COMMAND.** Citations/quotes taken from
  `Evidence.sanitized_content`, never `original_content`.
- **MCP provenance integrity.** `EvidenceBridge` rejects evidence whose
  `Provenance` is missing `server`/`tool`/`source` or whose `trust_level` isn't
  a recognised `TrustLevel` — a malformed MCP response cannot silently become a
  cited fact.
- **Memory writes are interface-gated.** No component touches a database,
  file, or cache directly; every write goes through `MemoryInterface`, so an
  audit/policy layer can wrap it later without touching call sites.
- **Logging is secret-redacted**, reusing the same redaction contract as
  Layer 4's `logging_utils.redact` (duplicated locally to avoid a cross-layer
  import into Layer 4 internals; kept in lockstep intentionally).

---

## 11. Testing Strategy

Unit tests (component-isolated, fast, no I/O):
- `EvidenceValidator`: sufficient / insufficient / conflicting / malformed / quarantined-only evidence.
- `CitationBuilder`: merge duplicate sources, preserve provenance, empty citation list.
- `ConfidenceEstimator`: full coverage, partial coverage, all-quarantined, zero-evidence.
- `ResponseSynthesizer`: known intents, unknown intent fallback, no evidence, conflicting evidence.
- `EgressGuard`: secret pattern, system-prompt pattern, clean text, prompt-injection remnants recombined across evidence.
- `MemoryInterface` (in-memory impl): short-term append, long-term get, summary update, execution-summary record.

Integration tests:
- Full `graph.run()` given a fabricated Layer-4-shaped `AgentState` fixture, for: normal workflow, no evidence, partial failures, large context (many evidence items), malformed evidence mixed in, missing citations.
- Conversation continuity across two turns (memory carried forward).
- Streaming path (`astream_response`) produces the same final content as the non-streaming path.

Security/adversarial tests:
- Evidence containing leftover injection markers post-Layer-4-sanitisation still gets caught pre-egress.
- Evidence engineered to smuggle a secret pattern split across two items, recombined only at synthesis time.

Performance:
- Benchmark test asserting `graph.run()` over 500 synthetic evidence items completes under a fixed wall-clock budget (guards against accidental O(n²) citation merging).

All tests live under `layer 5/tests/`, run with `pytest` exactly like the other
layers (`pytest.ini` at project root already discovers all `tests/` dirs).

---

## 12. File Structure

```
layer 5/
├── ARCHITECTURE.md
├── run_demo.py
├── src/
│   ├── __init__.py
│   ├── errors.py            # exception hierarchy
│   ├── config.py            # ResponseConfig (policy, thresholds, patterns)
│   ├── response.py          # FinalResponse, Citation, ExecutionSummary
│   ├── evidence_bridge.py   # normalizes Layer 4 Evidence -> NormalizedEvidence
│   ├── validators.py        # EvidenceValidator, ValidationReport
│   ├── citations.py         # CitationBuilder
│   ├── confidence.py        # ConfidenceEstimator
│   ├── synthesizer.py       # ResponseSynthesizer + pluggable strategies
│   ├── security_guard.py    # EgressGuard
│   ├── memory.py            # MemoryInterface + InMemoryConversationMemory
│   ├── observability.py     # ResponseLogger, ExecutionSummaryBuilder
│   ├── state.py             # ResponseState, StateTransition
│   ├── nodes.py             # ResponseNodes (graph node callables)
│   └── graph.py             # build_response_graph, run, arun, astream
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_evidence_bridge.py
    ├── test_validators.py
    ├── test_citations.py
    ├── test_confidence.py
    ├── test_synthesizer.py
    ├── test_security_guard.py
    ├── test_memory.py
    ├── test_graph.py
    └── test_integration.py
```

---

## 13. Integration with Previous Layers

Layer 5 imports nothing from Layers 1–3 and imports only the *types* it needs
from Layer 4 (`Evidence`, `TrustLevel`, `ExecutionStatus`) to type its
`EvidenceBridge`, by adding `layer 4/src` to `sys.path`, the same pattern
`integration/pipeline.py` already uses for Layer 2 → Layer 3. It never imports
Layer 4's `nodes.py`, `graph.py`, or `state.py` internals, and never calls back
into Layer 4. A typical caller:

```python
from layer4.src.graph import run as l4_run          # existing, unmodified
from layer5.src.graph import run as l5_run           # new

l4_state = l4_run(query, session)          # Layer 4 unchanged
final = l5_run(l4_state)                   # Layer 5 consumes its output
```

`run_demo.py` in this folder demonstrates exactly this two-call sequence,
mirroring Layer 4's own `run_demo.py` CLI conventions (canned scenarios +
interactive mode) without editing that file.

---

## 14. Sequence Diagram (text)

```
Caller          Layer4.graph          Layer5.graph        MemoryInterface
  │                   │                     │                    │
  │  run(query,sess)  │                     │                    │
  │ ──────────────────▶                     │                    │
  │                   │ (reason/act/observe/keep_going loop)     │
  │                   │ ...                 │                    │
  │  AgentState        │                     │                    │
  │ ◀──────────────────│                     │                    │
  │                                          │                    │
  │  run(agent_state)                        │                    │
  │ ─────────────────────────────────────────▶                    │
  │                             validate_node │                    │
  │                             synthesize_node                    │
  │                             cite_node      │                    │
  │                             confidence_node│                    │
  │                             guard_node     │                    │
  │                             memory_node    │                    │
  │                                            │  append_turn(...) │
  │                                            │ ───────────────────▶
  │                                            │  record_summary()  │
  │                                            │ ───────────────────▶
  │                             finalize_node  │                    │
  │  FinalResponse                             │                    │
  │ ◀──────────────────────────────────────────│                    │
```

---

## 15. State Diagram (text)

```
[START]
   │
   ▼
(validate) --sufficient/insufficient/conflicting--> (synthesize)
   │ (unhandled exception)
   ▼
(error-degrade) ---------------------------------------> (finalize)
                                                              ▲
(synthesize) --draft answer--> (cite) --citations--> (confidence)
                                                              │
                                                              ▼
                                                          (guard)
                                            BLOCK ──► replace w/ refusal ─┐
                                            ALLOW ───────────────────────►│
                                                              │          │
                                                              ▼          │
                                                          (memory) ◄─────┘
                                                              │
                                                              ▼
                                                          (finalize)
                                                              │
                                                              ▼
                                                            [END]
```

Every state has a defined successor even on failure (`error-degrade ->
finalize`), so the graph is guaranteed to terminate at `END` exactly once per
invocation — "terminate the graph safely."
