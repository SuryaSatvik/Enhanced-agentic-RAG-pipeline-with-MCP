# Layer 2 — Gateway & Security Plane

**Project:** Enhanced RAG → Agentic RAG (Tata Power Solar HR Assistant)
**Increment:** Layer 2 of 5 (Plane 2 in `Agentic_RAG_Architecture.pdf`)
**Scope decision (confirmed with stakeholder):** security *controls only* — auth stays the Layer 1 placeholder; LLM-backed input firewall behind an injectable classifier; fully self-contained (no new infrastructure).
**Status:** Implemented. 16 Layer 2 tests pass; all `app/` modules compile.

---

## 0. How to read this document

Layer 1 (the Client & Access Plane in `app/`) is a thin FastAPI surface that already exposes the seams Layer 2 plugs into: a permissive `AuthService`, skeleton middleware, a domain-exception hierarchy mapped centrally to HTTP, and an `AgentService` Protocol that is the *only* door to everything downstream. Layer 2 is the **first line of defence** that screens every chat turn **before** that door is opened. It adds nothing to the `AgentService` contract and performs no reasoning, retrieval, planning, or tool use.

The architecture is fixed. This document validates Layer 2 against it, then records the implementation, roadmap, and verification.

---

## Phase 1 — Architectural validation

### 1. Purpose

**Why Layer 2 exists.** The target system will route untrusted user text and untrusted document/tool output into a planning agent that can read an employee database, run Python, and (optionally) take actions. The architecture's governing invariant is the COMMAND/DATA trust model: only the authenticated user instruction and system prompt are commands; everything else is data. That invariant is worthless unless *something* screens input and bounds abuse before a model is ever invoked. Layer 2 is that something.

**What problem it solves.** It closes the "Security: none against injection" gap in the executive summary's comparison table. Concretely it (a) bounds how often any one principal can drive expensive downstream work, (b) classifies inbound instructions for prompt-injection/jailbreak attempts, (c) keeps secrets and PII out of logs, and (d) produces an audit trail of every security decision.

**Why isolate it into its own layer.** Three reasons. *Defence-in-depth*: the architecture explicitly wants layered controls (ingestion, input, boundary, egress) so a single bypass is contained by the next layer; the gateway is the "input" layer. *Cost containment*: rejecting a flood or an obvious attack here means the agent/model layers never spend tokens on it. *Separation of change*: security policy changes far more often than business logic; isolating it means tuning a threshold or swapping a classifier never touches a route or the agent.

**Architectural principles that justify it.** Single Responsibility (each control does one thing), Dependency Inversion (the gateway depends on Protocols, not concretions), fail-safe defaults (explicit fail-open/closed policy), and the reference design's own "stateless orchestrator, controls at the boundary" production-readiness rule.

### 2. Responsibilities

**MUST exist in Layer 2 (implemented now):**

| Responsibility | Why it belongs here | Why no other layer should own it | Consequence of violation |
|---|---|---|---|
| Per-principal rate limiting | It is a gate on *request admission*, before any work | If the agent owned it, the cost it's meant to prevent is already incurred | Cost blowout; brute-force injection campaigns |
| Input firewall (injection classification) | It judges the *inbound instruction*, the only thing known pre-agent | The agent must not be trusted to police the very text trying to subvert it | Injection reaches the reasoner; trust model defeated at the door |
| Redaction of telemetry | The gateway is what writes the first audit/log lines | Scattering redaction across layers guarantees a miss | Secrets/PII leak into logs — an exfiltration channel |
| Security audit trail | The gateway is where decisions are *made*, so it is where they must be recorded | Downstream layers don't see blocked requests at all | No forensics, no eval signal, no compliance story |
| Translating a decision into a transport result | Done by a one-line shim using Layer 1's existing exception→HTTP mapping | Security logic must stay transport-agnostic | Transport concerns leak into security code |

**MAY exist later (deliberately deferred):**

- Real OIDC/JWT authentication (the *identity* the gateway consumes). Today it consumes Layer 1's placeholder `AuthContext`. Deferred per the confirmed scope.
- Distributed (Redis) rate limiting for multi-replica deployments — same Protocol, different implementation.
- ML/embedding-based or Claude-based injection classifier — same `InjectionClassifier` Protocol.
- Per-tenant / per-route policy tiers, quotas, and allow-lists loaded from a policy file.

**DOES NOT belong here (out of scope, owned elsewhere):**

- **Egress output guard** (scanning *model answers* for secret/PII/system-prompt leakage). It is a different control owned by the Agent Orchestration layer — and it *cannot* exist yet because there is no model output to scan. Implementing it now would be premature Layer 3 work.
- **Document/tool-output sanitisation** (`<data>` wrapping, role-token neutralisation). That happens at the MCP boundary inside the agent loop, on observations — not on the user's request.
- **Row-level employee-DB scoping.** Enforced server-side in the Employee DB MCP. The gateway only guarantees identity is COMMAND-side; it does not run queries.
- **Any reasoning, retrieval, planning, or prompt construction.**

### 3. Scope

**Must implement now:** rate limiter (+ Protocol), LLM-backed input firewall (+ `InjectionClassifier` and `ClassifierLLM` Protocols, offline stub, fail policy), redactor, audit sink (+ Protocol), the `SecurityGateway` composition, DI providers, one enforcement dependency wired into the chat routes, Layer 2 settings, two new exceptions, a `Retry-After` mapping, and tests.

**Optional improvements (not done; cheap to add):** `audit_allow_decisions` flag exists but defaults off; a policies file; per-route rate buckets; structured OTel spans.

**Future placeholders (seams left, not built):** `RedisRateLimiter`, `ClaudeClassifierLLM`, database `AuditSink`, real `JwtAuthService` (Layer 1 already reserves the seam).

**Explicitly out of scope:** egress output guard, observation sanitisation, employee-DB RLS, agent/planner/retrieval/MCP — all later layers.

### 4. Layer boundaries

- **Can know:** the authenticated `AuthContext` (subject + permissions) produced by Layer 1; the raw request message; its own settings; the control Protocols.
- **Must never know:** how identity was authenticated (token formats, IdP), how the agent reasons, what the vector store or MCP servers are, any secret/credential material, downstream model internals.
- **Can call:** its injected controls (rate limiter, classifier, redactor, audit sink) and, indirectly via the injected `ClassifierLLM`, a classification model.
- **Must never call directly:** the `AgentService`, any MCP server, the vector store, the employee DB, or any tool. It sits *in front of* the `AgentService` seam and never crosses it.
- **Data in:** `{subject, session_id, message}`.
- **Data out:** a single `GatewayDecision` (`ALLOW` / `FLAG` / `BLOCK` + reason + correlation id), or a raised domain exception on block.
- **Transformations here:** classify text → verdict; consume quota → allow/deny; redact text → log-safe preview. It does **not** mutate, rewrite, summarise, or translate the user's message — sanitisation/rewriting of content belongs to the agent boundary, not the gateway.

### 5. Dependencies

| Dependency | Why required | Mandatory? | Replaceable? | Coupling introduced |
|---|---|---|---|---|
| `fastapi` / `starlette` | Already the app framework; DI + exception mapping reused | Yes (already present) | n/a | None new |
| `pydantic` / `pydantic-settings` | Already used for settings & models; Layer 2 settings extend the same object | Yes (already present) | n/a | None new |
| `httpx` | Only inside `OllamaClassifierLLM`, **lazily imported** | No | Yes (any HTTP client / SDK) | Isolated to one class; never imported by the stub or tests |
| stdlib `re`, `math`, `asyncio`, `logging`, `enum`, `uuid` | Redaction, token bucket, audit | Yes | n/a | None |

No ML framework, no Redis client, no auth SDK is pulled in. The LLM dependency is satisfied by the **Ollama service already in the baseline stack**, so the firewall adds no new infrastructure. Unnecessary libraries were rejected by design.

### 6. State

The gateway and its enforcement shim are **stateless** (matching the architecture's "stateless orchestrator" rule). The *only* state is inside the rate limiter — the per-principal token buckets:

- **Where:** in-memory dict in `InMemoryTokenBucketRateLimiter`, held by the process-singleton provider.
- **Lifetime:** process lifetime; a restart resets quotas. Acceptable because the limiter is a burst control, not a billing ledger.
- **Ownership:** the limiter instance owns it; nothing else reads or mutates it.
- **Cleanup:** buckets are self-expiring in effect (idle buckets simply refill to full; memory is bounded by number of distinct principals — a `RedisRateLimiter` with TTL is the scale path).

Everything else is stateless because statelessness makes the gateway horizontally scalable and trivially testable: each decision is a pure function of `(quota state, message, policy)`.

### 7. Configuration

All under the existing `APP_` env prefix, in `app/config.py`:

`security_enabled` (master switch), `rate_limit_capacity`, `rate_limit_refill_per_second`, `firewall_enabled`, `firewall_fail_closed`, `firewall_timeout_seconds`, `firewall_block_risk` (`low|medium|high`), `classifier_model`, `classifier_base_url` (unset ⇒ offline stub), `audit_allow_decisions`. Logging level/format reuse Layer 1's settings. Nothing security-relevant is hard-coded.

### 8. Error handling

| Failure | Detection | Logging | Recovery | Retry | User-facing | Escalation |
|---|---|---|---|---|---|---|
| Rate limit exceeded | Token bucket empty | Audit `rate_limited` + warning | Reject, return quota | Client retries after `Retry-After` | `429 rate_limited` + `Retry-After` | Tune capacity/refill |
| Injection (high risk) | Classifier verdict | Audit `injection_blocked` (redacted preview) | Reject before agent | None | `403 request_blocked` + correlation id | Eval harness regression |
| Suspicious (low/med) | Classifier verdict | Audit `injection_flagged` | Forward with FLAG | n/a | Normal answer (flag logged) | Review flagged stream |
| Classifier unavailable | `ClassifierLLMError` / unparseable reply | Warning | **Fail-open** (allow+flag) or **fail-closed** (block) per config | n/a | Allowed or `403` | Page if fail-closed |
| Audit sink failure | Exception in `emit` | Swallowed + logged | Best-effort; request proceeds | n/a | None | Sink health alert |

No failure in a security control is allowed to crash the request path; every path resolves to a defined decision.

### 9. Logging & observability

**Logged:** security decisions as structured audit events (`event`, `subject`, `session_id`, `correlation_id`, `decision`, `risk`, `block_reason`, redacted `preview`, timestamp) on a dedicated `audit` logger; classifier-unavailable warnings; the existing Layer 1 access line + request id. **Never logged:** raw user messages (only a *redacted* preview), secrets, PII, credentials, or system-prompt text. **Correlation:** Layer 1's request-id context var stamps every line; each `GatewayDecision` also carries its own `correlation_id` returned to the client on block. **Tracing/monitoring:** the audit stream is JSON-per-line and trivially shipped to a SIEM; the `AuditSink` Protocol is the seam for OTel/Kafka later. `attack-success-rate` and `benign-refusal-rate` (from the eval framework) are computable directly from the audit stream.

### 10. Security

- **Authentication:** consumed, not performed (Layer 1 placeholder; real OIDC deferred).
- **Authorization:** the chat route already enforces `chat:invoke`; identity is COMMAND-side and never read from message text.
- **Input validation:** Pydantic at the route (length, no extra fields) *plus* the firewall's semantic classification.
- **Output validation:** explicitly **not** here (egress guard is a later layer) — called out so it isn't mistakenly assumed.
- **Prompt-injection:** the firewall fences the user text as DATA in the classifier prompt and treats "instructions to the classifier" as a signal, so the firewall itself cannot be injection-bypassed.
- **Secrets/PII:** redacted out of all telemetry; no secret ever enters the gateway's context.
- **Rate limiting:** per principal, identity-keyed.
- **Defence-in-depth:** this is the "input" layer of the four-layer model; a bypass here is still caught downstream.

### 11. Scalability

- **10 users:** in-memory everything; trivial.
- **100 users:** unchanged; single replica fine.
- **1,000 users:** still fine on one replica; classifier latency/cost becomes the main cost lever — `firewall_block_risk` and `firewall_timeout_seconds` tune it; the cheap rate-limit check runs first to shed load before classification.
- **100,000 users / multi-replica:** the **only** redesign is the rate limiter — swap `InMemoryTokenBucketRateLimiter` for a `RedisRateLimiter` (shared bucket state) behind the same Protocol; and the classifier scales horizontally as a stateless service. Nothing else changes because the gateway is stateless and identity-keyed. **Scales naturally:** firewall, redactor, audit (append-only), enforcement shim. **Needs redesign at scale:** in-memory rate-limit state (anticipated; seam already present).

### 12. Extensibility

Every control is a Protocol with one injected default. Adding a capability = add an implementation + change one DI provider; routes and the gateway never change. The `GatewayDecision`/`FirewallVerdict` value objects are additive (new fields default-safe, as the `retry_after_seconds` addition demonstrated). No future functionality is implemented — only the seams for it exist.

### 13. Trade-offs

| Decision | Chosen | Alternatives | Why chosen |
|---|---|---|---|
| Enforcement point | FastAPI **dependency** on the chat route (+ inline on WS) | Pure ASGI middleware | A dependency sees the *parsed* body and the resolved `AuthContext`; middleware would re-parse and re-auth. Cost: WS needs an inline call (documented). |
| Firewall engine | **LLM classifier** behind a Protocol, offline stub default-for-tests | Pure regex heuristics | Accuracy on novel/obfuscated attacks; Protocol keeps it swappable and testable. Cost: latency/cost in prod, mitigated by rate-limit-first ordering + timeout + fail policy. |
| Rate-limit state | **In-memory token bucket** | Redis now; fixed window | Zero new infra (confirmed scope); bursts allowed, sustained rate bounded. Cost: per-process state — Redis seam ready for scale. |
| Block signalling | **Return a decision**, raise only in a thin shim | Raise from inside the gateway | Pure, unit-testable security logic with no transport types. |
| Suspicious handling | **FLAG (forward + annotate)**, block only on high risk | Block anything suspicious | Matches the spec's "don't auto-block benign"; keeps benign-refusal-rate low. |

### 14. Common mistakes (and how this design avoids them)

1. **Trusting the agent to self-police injection.** Wrong because the attack targets the agent. Avoided: classification happens *before* the agent, on the COMMAND-side text, fenced as DATA to the classifier.
2. **Letting the model choose identity / reading `employee_id` from text.** Avoided: identity is consumed from `AuthContext` only; the gateway never parses identity from the message.
3. **Logging the raw prompt for "debuggability."** Turns logs into a PII/secret sink. Avoided: redact-then-truncate previews only.
4. **Crashing the request when the classifier is down.** Avoided: explicit fail-open/closed policy; all classifier errors are contained.
5. **Conflating ingress firewall with egress output guard.** Avoided: egress is explicitly out of scope and documented as a later layer.
6. **Hard-coding thresholds/URLs.** Avoided: everything is settings-driven and feature-flagged.
7. **Coupling security to a specific limiter/model/sink.** Avoided: Protocols + DI; one provider per swap.
8. **Rate-limiting by IP behind a proxy.** Avoided: keyed by authenticated principal.

### 15. Assumptions (verified before building)

Resolved via stakeholder Q&A: (a) Layer 2 = Gateway & Security Plane ✔; (b) controls only, auth stays placeholder ✔; (c) LLM-backed firewall ✔; (d) self-contained, no new infra ✔. Remaining standing assumptions, all low-risk and seam-backed: identity arrives via `AuthContext` (true today); the baseline Ollama endpoint is the classifier backend in non-test environments (configurable; stub otherwise); single-replica deployment for now (Redis seam ready). No blocking unknowns remained, so implementation proceeded.

---

## Phase 2 — Implementation design

### Folder structure (new + touched)

```
app/
  security/                 # NEW — Layer 2 package
    __init__.py             # package contract & boundary doc
    types.py                # value objects: RiskLevel, Decision, BlockReason,
                            #   FirewallVerdict, GatewayDecision, AuditEvent
    redaction.py            # Redactor (regex + entropy) for log-safe text
    audit.py                # AuditSink Protocol, LoggingAuditSink, NullAuditSink
    ratelimit.py            # RateLimiter Protocol, InMemoryTokenBucketRateLimiter
    llm.py                  # ClassifierLLM Protocol, StubClassifierLLM, OllamaClassifierLLM
    firewall.py             # InjectionClassifier Protocol, LLMInjectionClassifier, AllowAllClassifier
    gateway.py              # SecurityGateway — composes the controls
  config.py                 # +Layer 2 settings (additive)
  exceptions.py             # +RateLimitedError, +RequestBlockedError (additive)
  dependencies.py           # +providers, +enforce_security_gateway (additive)
  middleware.py             # +Retry-After mapping in _error_response (additive)
  api.py                    # chat route gets gateway dependency; WS enforces inline
tests/
  test_security.py          # NEW — 16 tests (controls, gateway, route integration)
```

### Purpose of each file / class / function (public surface)

- **types.py** — `RiskLevel` (ordered bands), `Decision` (ALLOW/FLAG/BLOCK), `BlockReason`, `FirewallVerdict` (risk, is_injection, categories, rationale, classifier), `GatewayDecision` (terminal verdict + correlation id + optional `retry_after_seconds`), `AuditEvent` (redacted, serialisable). Pure data; no behaviour, no framework imports.
- **redaction.py** — `Redactor.redact(text)` masks emails, API-key prefixes, bearer tokens, PEM keys, phone/PAN/Aadhaar, and high-entropy opaque tokens; `Redactor.preview(text)` redacts then truncates for audit.
- **audit.py** — `AuditSink` Protocol; `LoggingAuditSink` (one JSON line on the `audit` logger, never raises); `NullAuditSink` (tests).
- **ratelimit.py** — `RateLimiter` Protocol; `RateLimitResult`; `InMemoryTokenBucketRateLimiter.check(key)` (async, lock-guarded, refill-on-read).
- **llm.py** — `ClassifierLLM` Protocol (`complete(system, user, timeout_s)`); `StubClassifierLLM` (deterministic, offline); `OllamaClassifierLLM` (lazy-`httpx`, JSON-constrained); `ClassifierLLMError`.
- **firewall.py** — `InjectionClassifier` Protocol; `LLMInjectionClassifier` (fences input as DATA, parses JSON verdict, applies fail policy); `AllowAllClassifier` (diagnostics/tests).
- **gateway.py** — `SecurityGateway.evaluate(subject, session_id, message)` runs rate-limit → firewall → audit and returns a `GatewayDecision`. Pure; transport-free.
- **dependencies.py** — `get_rate_limiter`, `get_classifier_llm`, `get_injection_classifier`, `get_audit_sink`, `get_redactor`, `get_security_gateway` (singletons); `enforce_security_gateway` (request dependency that raises `RateLimitedError`/`RequestBlockedError` on block, else returns the decision).
- **api.py** — `/chat` gains `gateway_decision: GatewayDecisionDep` (runs before delegating to `AgentService`; logs FLAG); `/ws/chat` calls `gateway.evaluate` per frame and emits an error frame on block.

### Data flow / request & response lifecycle

```
client → /chat
  → require_permission(chat:invoke)        [Layer 1]
  → get_auth_context → AuthContext         [Layer 1, placeholder]
  → enforce_security_gateway               [Layer 2]
        SecurityGateway.evaluate:
          rate_limiter.check(subject)  ── empty ─→ BLOCK(rate_limited) ─→ RateLimitedError → 429 + Retry-After
          classifier.classify(message) ── high+injection ─→ BLOCK(injection) ─→ RequestBlockedError → 403
                                       ── low/med ─→ FLAG (audited, forwarded)
                                       ── none ─→ ALLOW
          audit_sink.emit(redacted event)
  → get_session_context                    [Layer 1]
  → AgentService.process_chat(...)         [seam → future Layer 3; EchoAgentService today]
  → ChatResponse → client
```

A BLOCK short-circuits **before** `get_session_context` and the `AgentService` call — no downstream/model work happens. ALLOW/FLAG pass through unchanged; the FLAG annotation is logged today and is the documented forward-point once the agent layer exists (the `AgentService` contract is **not** modified by Layer 2).

### Interaction with Layer 1 / Layer 3

- **Layer 1:** consumes `AuthContext`, reuses the exception→HTTP middleware (the two new exceptions map automatically), reuses logging/correlation. No Layer 1 behaviour is changed except additive wiring.
- **Layer 3 (future):** untouched. The `AgentService` Protocol is identical. Layer 2 forwards ALLOW/FLAG and never crosses the seam.

---

## Phase 3 — Implementation roadmap (as executed)

| # | Objective | Files | Verify | Failure points | Rollback |
|---|---|---|---|---|---|
| 1 | Value objects | `security/types.py` | compiles; enums ordered | risk ordering | delete file |
| 2 | Redaction | `security/redaction.py` | masks email/key/entropy | false negatives | delete file |
| 3 | Audit | `security/audit.py` | emits JSON, never raises | logger config | delete file |
| 4 | Rate limiter | `security/ratelimit.py` | blocks after capacity; per-principal | lock/loop binding | delete file |
| 5 | LLM seam + firewall | `security/llm.py`, `security/firewall.py` | stub flags/passes; fail-open/closed | JSON parse, timeout | delete files |
| 6 | Gateway | `security/gateway.py` | block/allow/flag/rate paths | ordering | delete file |
| 7 | Wiring | `config.py`, `exceptions.py`, `dependencies.py`, `middleware.py`, `api.py` | routes return 403/429/200 | DI keys, WS path | revert additive edits |
| 8 | Tests + run | `tests/test_security.py` | suite green | fixtures, sync | n/a |

Each milestone compiled before the next. Only proceed-on-green was honoured.

---

## Phase 4 — Code quality notes

Clean architecture (one responsibility per module), SOLID where it earns its keep (Protocols for every control = DIP + OCP), minimal coupling (no control imports another; all meet at the gateway), DI throughout (every seam overridable in tests via `app.dependency_overrides`), full type hints, docstrings that explain *architectural decisions* not syntax, no duplicated logic, and no hidden side effects (the only side effects — audit emit, quota decrement — are explicit and isolated).

---

## Final deliverable

**Architecture validation summary.** Layer 2 = Plane 2 (Gateway & Security). It implements the four ingress controls, respects every boundary, and adds nothing to the `AgentService` seam.

**Responsibility checklist.** ✅ rate limiting · ✅ input firewall · ✅ telemetry redaction · ✅ audit · ✅ decision→transport shim · ⛔ egress guard (later) · ⛔ observation sanitisation (later) · ⛔ employee-DB RLS (later) · ⛔ real auth (deferred) · ⛔ reasoning/retrieval/tools (later).

**Boundary verification.** ✅ consumes `AuthContext`; ✅ never authenticates; ✅ never calls `AgentService`/MCP/DB; ✅ in = `{subject, session_id, message}`, out = `GatewayDecision`/exception; ✅ no message mutation.

**File-by-file.** See Phase 2.

**Data-flow.** See Phase 2 — BLOCK short-circuits before any downstream/model call.

**Security checklist.** ✅ identity COMMAND-side · ✅ injection screened pre-agent · ✅ firewall itself injection-resistant (DATA-fenced) · ✅ secrets/PII redacted from logs · ✅ per-principal limits · ✅ fail-safe policy · ✅ defence-in-depth (input layer) · ➖ egress validation explicitly deferred.

**Scalability checklist.** ✅ stateless gateway · ✅ identity-keyed · ✅ rate-limit-first load shedding · ⚠️ in-memory quota → Redis seam at multi-replica.

**Testing checklist.** 16 Layer 2 tests green: redactor (3), rate limiter (2), classifier incl. fail-open/closed (4), gateway composition (3), route integration 403/429/200 + disabled (4). All `app/` modules compile. (One pre-existing Layer 1 test, `test_request_id_header_present`, fails in this sandbox's newer Starlette and fails identically on the frozen Layer 1 copy — environment-induced, not a Layer 2 regression.)

**Future-compatibility checklist.** ✅ Redis limiter seam · ✅ Claude/ML classifier seam · ✅ DB/OTel audit seam · ✅ real OIDC seam (Layer 1) · ✅ FLAG forward-point documented · ✅ additive value objects.

**Risks / technical debt.** (1) Firewall accuracy depends on the chosen model — mitigated by the Protocol + the eval harness. (2) In-memory quota resets on restart and isn't shared — acceptable now, Redis seam ready. (3) FLAG is logged but not yet forwarded downstream (no agent layer exists) — intentional, contract-stable.

**Confirmation.** Layer 2 respects the overall Agentic RAG architecture and does not implement or alter the responsibilities of any future layer (Planner, Agent, Retrieval, MCP, Memory, Evaluation) or modify the `AgentService` boundary.
