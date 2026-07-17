"""
Action executor — the heart of the execution layer.

PURPOSE
-------
Take the tool invocations the *reasoning* layer already decided
(``ActionRequest``s) and actually run them: validate, dispatch, retry, time out,
measure, and capture provenance — turning every possible outcome (success,
empty, timeout, transport failure, malformed payload, retry exhaustion) into a
structured ``ActionOutcome``. It NEVER decides which tool to use and NEVER lets a
raw exception or raw payload escape to Claude.

RESPONSIBILITY
--------------
* validate the requested tool exists + arguments satisfy the schema
* dispatch through the registry/transport
* enforce per-tool timeout (``asyncio.wait_for``)
* retry transient failures with bounded exponential backoff
* capture latency, attempts, observation size, provenance
* run *independent* actions concurrently (bounded by a semaphore)
* convert every failure mode into a structured ActionOutcome

INPUTS / OUTPUTS
----------------
Input : ``ActionRequest`` (one or many) + a trusted ``CallContext``.
Output: ``ActionOutcome`` (one per request), always well-formed.

INTERACTION WITH OTHER LAYERS
-----------------------------
Sits between the Reason node (which produced ``next_actions``) and the
ObservationProcessor (which seals outcomes into Evidence). Depends only on the
``ToolRegistry`` abstraction (DIP) — not on any concrete transport.

FUTURE EXTENSIBILITY
--------------------
The retry/timeout policy is config-driven; distributed execution swaps the local
``asyncio.gather`` fan-out for a remote work queue without changing call sites.
"""
from __future__ import annotations

import asyncio
import time
from typing import Sequence

from .actions import ActionOutcome, ActionRequest, RawToolResult
from .config import ExecutionConfig, ToolSpec
from .context import CallContext
from .logging_utils import StructuredLogger, default_logger
from .metrics import (
    ExecutionMetrics,
    ExecutionStatus,
    Provenance,
    estimate_cost_usd,
    estimate_tokens,
)
from .registry import SchemaValidationError, ToolRegistry, UnknownToolError
from .transports import TransportError

# Exceptions treated as transient (worth a retry).
_TRANSIENT = (TransportError, asyncio.TimeoutError, ConnectionError, OSError)


class ActionExecutor:
    """Executes reasoning-selected actions; emits structured outcomes only."""

    def __init__(
        self,
        registry: ToolRegistry,
        config: ExecutionConfig | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._registry = registry
        self._config = config or ExecutionConfig()
        self._log = logger or default_logger
        self._semaphore = asyncio.Semaphore(self._config.max_parallelism)

    # --- single execution ---------------------------------------------------
    async def execute_one(
        self, request: ActionRequest, context: CallContext, iteration: int = 0
    ) -> ActionOutcome:
        """Run one action with validation, timeout and bounded retries."""
        request_id = Provenance.new_request_id()

        # 1. Existence + schema validation happen before any dispatch.
        try:
            spec = self._registry.get_spec(request.tool)
        except UnknownToolError:
            return self._invalid(request, request_id,
                                 f"unknown tool {request.tool!r}",
                                 ExecutionStatus.INVALID_REQUEST,
                                 server="<unrouted>", source="<none>", authority=0)
        try:
            self._registry.validate_arguments(request.tool, request.arguments)
        except SchemaValidationError as exc:
            return self._invalid(request, request_id, str(exc),
                                 ExecutionStatus.INVALID_REQUEST,
                                 server=spec.server, source=spec.source,
                                 authority=spec.authority)

        timeout = spec.timeout_s or self._config.default_timeout_s
        max_retries = (spec.max_retries if spec.max_retries is not None
                       else self._config.default_max_retries)

        started = time.time()
        t0 = ExecutionMetrics.start()
        attempts = 0
        last_status = ExecutionStatus.TRANSPORT_ERROR
        last_error: str | None = None
        result: RawToolResult | None = None

        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            try:
                async with self._semaphore:
                    result = await asyncio.wait_for(
                        self._registry.dispatch(
                            request.tool, request.arguments, context),
                        timeout=timeout,
                    )
                # Interpret the transport result.
                if result.is_error:
                    last_status = ExecutionStatus.TOOL_ERROR
                    last_error = self._safe_error(result.text)
                elif result.is_empty:
                    last_status = ExecutionStatus.EMPTY
                    last_error = None
                    break  # empty is a terminal, non-retryable success
                else:
                    last_status = ExecutionStatus.SUCCESS
                    last_error = None
                    break
            except asyncio.TimeoutError:
                last_status = ExecutionStatus.TIMEOUT
                last_error = f"timed out after {timeout}s"
            except SchemaValidationError as exc:  # defensive (validated above)
                last_status = ExecutionStatus.INVALID_REQUEST
                last_error = str(exc)
                break
            except _TRANSIENT as exc:
                last_status = ExecutionStatus.TRANSPORT_ERROR
                last_error = self._safe_error(str(exc))
            except Exception as exc:  # malformed/unexpected — never crash graph
                last_status = ExecutionStatus.MALFORMED_RESPONSE
                last_error = self._safe_error(str(exc))
                break  # unexpected errors are not retried blindly

            # Backoff before the next attempt (if any remain).
            if attempt < max_retries and last_status in (
                ExecutionStatus.TIMEOUT, ExecutionStatus.TRANSPORT_ERROR,
                ExecutionStatus.TOOL_ERROR,
            ):
                await asyncio.sleep(self._backoff(attempt))
            else:
                break

        # If retries were available and we still failed transiently, mark it.
        if (last_status not in (ExecutionStatus.SUCCESS, ExecutionStatus.EMPTY)
                and attempts > 1
                and last_status in (ExecutionStatus.TIMEOUT,
                                    ExecutionStatus.TRANSPORT_ERROR,
                                    ExecutionStatus.TOOL_ERROR)):
            final_status = ExecutionStatus.RETRY_EXHAUSTED
        else:
            final_status = last_status

        latency_ms = (ExecutionMetrics.start() - t0) * 1000.0
        outcome = self._finalize(
            request, request_id, spec, final_status, latency_ms, attempts,
            started, result if final_status.ok else None, last_error,
        )
        self._log.info(
            "tool_execution",
            iteration=iteration,
            **outcome.to_log(),
        )
        return outcome

    # --- parallel execution -------------------------------------------------
    async def execute_many(
        self,
        requests: Sequence[ActionRequest],
        context: CallContext,
        iteration: int = 0,
    ) -> list[ActionOutcome]:
        """
        Run independent actions concurrently. Partial failures are isolated:
        one failing action never cancels the others, and every request yields
        exactly one ActionOutcome (order preserved).
        """
        if not requests:
            return []
        if len(requests) == 1:
            return [await self.execute_one(requests[0], context, iteration)]

        tasks = [
            asyncio.create_task(self.execute_one(req, context, iteration))
            for req in requests
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outcomes: list[ActionOutcome] = []
        for req, res in zip(requests, results):
            if isinstance(res, ActionOutcome):
                outcomes.append(res)
            else:  # a bug inside execute_one — still must not crash the graph
                outcomes.append(self._invalid(
                    req, Provenance.new_request_id(),
                    self._safe_error(str(res)),
                    ExecutionStatus.MALFORMED_RESPONSE,
                    server="<unknown>", source="<none>", authority=0,
                ))
        return outcomes

    # --- helpers ------------------------------------------------------------
    def _backoff(self, attempt: int) -> float:
        delay = self._config.retry_base_delay_s * (2 ** attempt)
        return min(delay, self._config.retry_max_delay_s)

    @staticmethod
    def _safe_error(message: str, limit: int = 200) -> str:
        """Trim error text so internal detail/secrets aren't echoed wholesale."""
        flat = " ".join(message.split())
        return flat[:limit]

    def _finalize(
        self,
        request: ActionRequest,
        request_id: str,
        spec: ToolSpec,
        status: ExecutionStatus,
        latency_ms: float,
        attempts: int,
        started: float,
        result: RawToolResult | None,
        error: str | None,
    ) -> ActionOutcome:
        text = result.text if result else ""
        tokens = estimate_tokens(text)
        metrics = ExecutionMetrics(
            tool=request.tool,
            server=spec.server,
            status=status,
            latency_ms=round(latency_ms, 3),
            attempts=attempts,
            started_at=started,
            finished_at=time.time(),
            observation_bytes=len(text.encode("utf-8")),
            approx_tokens=tokens,
            approx_cost_usd=estimate_cost_usd(tokens),
        )
        provenance = Provenance(
            request_id=request_id,
            server=spec.server,
            tool=request.tool,
            transport=self._registry.transport_kind(request.tool),
            source=spec.source,
            authority=spec.authority,
        )
        return ActionOutcome(
            request=request, status=status, metrics=metrics,
            provenance=provenance, result=result, error=error,
        )

    def _invalid(
        self,
        request: ActionRequest,
        request_id: str,
        error: str,
        status: ExecutionStatus,
        server: str,
        source: str,
        authority: int,
    ) -> ActionOutcome:
        """Build an outcome for requests that never reach the transport."""
        now = time.time()
        metrics = ExecutionMetrics(
            tool=request.tool, server=server, status=status,
            latency_ms=0.0, attempts=0, started_at=now, finished_at=now,
        )
        provenance = Provenance(
            request_id=request_id, server=server, tool=request.tool,
            transport="<none>", source=source, authority=authority,
        )
        self._log.warning("tool_rejected", tool=request.tool,
                          status=status.value, error=error)
        return ActionOutcome(request=request, status=status, metrics=metrics,
                            provenance=provenance, result=None, error=error)


__all__ = ["ActionExecutor"]
