# Layer 4 — Action Execution & Observation Layer

The fourth architectural layer of the Production-Grade Agentic RAG stack
(`Agentic_RAG_Architecture.pdf`). It implements the spec's `act` + `observe` +
`keep_going` nodes (§10.1): it sits between the **Reasoning & Routing** layer
(Layer 3) and the **Output Guard**, and *executes the decisions reasoning already
made* — nothing more.

```
Firewall (L1) → Planner (L2) → Reason (L3) → ┌─────────────────────────────┐ → Output Guard
                                             │  ACTION EXECUTION + OBSERVE  │
                                             └─────────────────────────────┘
              reason ─► act ─► observe ─► keep_going ─► reason | guard
```

This layer **never reasons, never selects tools, never writes answers, and never
lets a raw tool response reach the model.** Its job begins after the Reason node
emits `next_actions` and ends when control returns to Reason (CONTINUE) or exits
to the Output Guard (STOP).

## The six MCP servers (spec §5)

The execution surface is exactly the architecture's six servers — an HR /
leave-management assistant — declared in `config.py` and reached through the
registry. None are hard-coded in the executor; adding a server is a config edit.

| Server | Tools (spec §5) | Trust source / authority |
|---|---|---|
| **Filesystem** | `list_files`, `read_file`, `search_files` | filesystem / 40 |
| **Vector DB (HNSW)** | `vector_search` (k, ef, filter), `get_by_id` | signed_policy / 100 |
| **Employee DB** | `get_my_profile`, `get_leave_balance`, `check_eligibility` | employee_db / 90 |
| **HRIS / Calendar** | `check_calendar`, `submit_leave_request` (HITL) | hris / 80 |
| **Web Search** | `web_search`, `fetch_url` | web_search / 10 |
| **Python exec** | `run_python` (sandboxed) | run_python / 90 |

Identity (`employee_id`) is bound from the trusted session and **never** read
from model arguments or tool output — the IDOR / row-level control (§7.2).

## Module map

| Module | Responsibility |
|---|---|
| `src/config.py` | Declarative servers/tools/transports + schemas. `default_config()` is the six-server spec surface. |
| `src/compat.py` | Bridges to Layer 3's trust model + backends (single source of truth). |
| `src/metrics.py` | `ExecutionMetrics`, `Provenance`, `ExecutionStatus`, `TrustLevel`. |
| `src/actions.py` | `ActionRequest` (in), `RawToolResult`/`ResultItem` (transport out), `ActionOutcome`. |
| `src/evidence.py` | The immutable **`Evidence`** object — the only thing reasoning consumes; `as_data_block()` is the spec's `<data source=…>…</data>` wrap. |
| `src/context.py` | `CallContext` — trusted per-turn identity (IDOR boundary). |
| `src/transports.py` | Async `Transport` + **real MCP clients**: streamable-HTTP, SSE, stdio, plus in-memory. |
| `src/backends.py` | In-memory HR adapter binding the six servers to the in-process Layer 3 backends. |
| `src/registry.py` | Configuration-driven `ToolRegistry`: existence + schema validation + dispatch. Hot-swappable. |
| `src/executor.py` | `ActionExecutor`: validate → dispatch → timeout → retry → measure → parallel. Failures become structured outcomes. |
| `src/observation.py` | `ObservationProcessor`: sanitise + quarantine → `Evidence` (one per document). |
| `src/continuation.py` | `ContinuationChecker`: structured `CONTINUE`/`STOP` only. |
| `src/state.py` | `AgentState` (backward compatible with Layer 3) + `StateTransition` pure patch builders. |
| `src/reasoning_adapter.py` | Thin bridge to Layer 3's `classify`/`plan_for`; maps plan steps → tool calls. |
| `src/nodes.py` | LangGraph nodes (`reason/act/observe/keep_going/guard`) + routers (DI). |
| `src/graph.py` | Compiles the integrated `StateGraph`; `run`/`arun` entry points. |

## COMMAND / DATA trust model (spec §7)

Only the **system prompt** and the **authenticated user query** are COMMANDs.
Every tool output is **DATA**. `ObservationProcessor` seals each returned
document into an `Evidence` whose `trust_level` is `DATA` (or `QUARANTINED` when
injection-like content is detected), wrapped as `<data source=…>…</data>`. Facts
and citations are preserved; only imperative spans / role tokens are neutralised.
Per-document authority is preserved so a signed policy (100) outranks a planted
filesystem addendum (40) or an attacker web result (10).

## Parallelism (spec §4)

The canonical example is realised directly: for a leave-carryover query the
caller's **balance (Employee DB)** and the **policy (Vector DB)** are independent,
so both are dispatched in a single turn and executed concurrently
(`asyncio.gather`), then the Python compute step runs in the next turn.

## Real network MCP clients

`transports.py` implements genuine MCP JSON-RPC clients (`initialize` →
`tools/call`) over streamable-HTTP, SSE, and stdio. To point a server at a real
endpoint, change only its `transport` block in config — no executor, observation,
or graph change:

```python
{"name": "vector_db",
 "transport": {"kind": "streamable_http", "url": "https://vectordb.internal/mcp",
               "headers": {"Authorization": "Bearer ..."}},
 "tools": [...]}
```

The in-memory transport keeps the demo + tests fully offline and reproducible.

## Run

```bash
cd "layer 4"
python3 -m pip install -r requirements.txt
python3 run_demo.py      # six HR scenarios end-to-end
python3 -m pytest -q     # 63 tests
```

## Tests (63)

Unit (evidence, observation, state, continuation, registry), async execution,
timeouts, retries + retry-exhaustion, malformed responses, empty/tool-error
outcomes, parallel + partial-failure isolation, real HTTP MCP client path (via
`httpx.MockTransport`), and full graph integration: parallel balance+policy,
poisoned-corpus + web defence, indirect injection in a document, HITL leave
draft, IDOR identity binding, and disclosure refusal.

## Extensibility

* **New MCP server** → add a server block to config.
* **New transport** (gRPC, websocket) → implement `Transport`, register in the factory.
* **Live LLM reasoner** → replace `reasoning_adapter`; executor untouched.
* **Distributed execution** → swap the executor's `asyncio.gather` fan-out for a remote queue.
* **Real Layer 5 guard** → extend `guard_node` at the existing seam.
