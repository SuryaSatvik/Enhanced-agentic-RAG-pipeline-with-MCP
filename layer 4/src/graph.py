"""
Integrated LangGraph for the Action Execution & Observation layer.

PURPOSE
-------
Assemble the layer's components (via dependency injection) and wire them into the
existing orchestration topology *without redesigning it*:

    START ─► reason ─► act ─► observe ─► keep_going ─► reason
                 │                                  │
                 └──────────────► guard ◄───────────┘ ─► END

RESPONSIBILITY
--------------
* construct the registry / executor / processor / continuation checker from a
  ``LayerConfig`` (configuration-driven, hot-swappable servers)
* compile the StateGraph with the Reason→Action→Observation→Continuation loop
* expose a synchronous ``run`` helper plus an async ``ainvoke`` path

INPUTS / OUTPUTS
----------------
Input : query + trusted session (+ hardened/fixtures scenario hooks).
Output: the final ``AgentState`` (final_answer, evidence, telemetry, events).

INTERACTION WITH OTHER LAYERS
-----------------------------
Reuses Layer 3's trust model + backends (through ``compat``/``backends``) and
Layer 3's planner (through ``reasoning_adapter``). The Output Guard node is a
seam for the real Layer 5. Backward compatible with Layer 3 state keys.

FUTURE EXTENSIBILITY
--------------------
Point any server's ``transport`` at ``streamable_http``/``sse``/``stdio`` in the
config to turn it into a real network MCP client — no graph change required.
"""
from __future__ import annotations

import asyncio
from typing import Any, Mapping

from langgraph.graph import START, END, StateGraph

from .backends import make_hr_handler
from .config import LayerConfig, default_config
from .continuation import ContinuationChecker
from .executor import ActionExecutor
from .logging_utils import StructuredLogger, default_logger
from .nodes import ExecutionNodes
from .observation import ObservationProcessor
from .registry import ToolRegistry
from .state import AgentState, initial_execution_state


def build_components(
    config: LayerConfig,
    hardened: bool = True,
    fixtures: Mapping[str, Any] | None = None,
    logger: StructuredLogger | None = None,
) -> tuple[ToolRegistry, ExecutionNodes]:
    """Construct the wired component graph (registry + nodes) via DI."""
    fx = dict(fixtures or {})
    log = logger or default_logger

    # In-memory backend factory bound to this run's scenario.
    handler_factories = {
        "hr": lambda: make_hr_handler(hardened=hardened, fixtures=fx),
    }
    registry = ToolRegistry(config, handler_factories=handler_factories)
    executor = ActionExecutor(registry, config.execution, logger=log)
    processor = ObservationProcessor()
    checker = ContinuationChecker()
    nodes = ExecutionNodes(registry, executor, processor, checker, logger=log)
    return registry, nodes


def build_execution_graph(
    config: LayerConfig | None = None,
    hardened: bool = True,
    fixtures: Mapping[str, Any] | None = None,
    logger: StructuredLogger | None = None,
):
    """Compile the integrated StateGraph. Returns (compiled_app, registry)."""
    cfg = config or default_config()
    registry, nodes = build_components(cfg, hardened, fixtures, logger)

    g = StateGraph(AgentState)
    g.add_node("reason", nodes.reason_node)
    g.add_node("act", nodes.act_node)            # async node — dispatch MCP tools
    g.add_node("observe", nodes.observe_node)    # sanitise + tag DATA
    g.add_node("keep_going", nodes.keep_going_node)
    g.add_node("guard", nodes.guard_node)

    g.add_edge(START, "reason")
    g.add_conditional_edges("reason", nodes.route_after_reason,
                            {"act": "act", "guard": "guard"})
    g.add_edge("act", "observe")
    g.add_edge("observe", "keep_going")
    g.add_conditional_edges("keep_going", nodes.route_after_keep_going,
                            {"reason": "reason", "guard": "guard"})
    g.add_edge("guard", END)

    return g.compile(), registry


def _seed_state(
    query: str, session: Mapping[str, Any], cfg: LayerConfig,
    hardened: bool, fixtures: Mapping[str, Any] | None,
) -> dict:
    state = initial_execution_state(cfg.execution)
    state.update({
        "query": query,
        "session": dict(session),
        "hardened": hardened,
        "fixtures": dict(fixtures or {}),
    })
    return state


async def arun(
    query: str,
    session: Mapping[str, Any],
    *,
    config: LayerConfig | None = None,
    hardened: bool = True,
    fixtures: Mapping[str, Any] | None = None,
    logger: StructuredLogger | None = None,
    recursion_limit: int = 50,
) -> AgentState:
    """Async entry point. Closes transports when done."""
    cfg = config or default_config()
    app, registry = build_execution_graph(cfg, hardened, fixtures, logger)
    try:
        result = await app.ainvoke(
            _seed_state(query, session, cfg, hardened, fixtures),
            config={"recursion_limit": recursion_limit},
        )
        return result
    finally:
        await registry.aclose()


def run(
    query: str,
    session: Mapping[str, Any],
    *,
    config: LayerConfig | None = None,
    hardened: bool = True,
    fixtures: Mapping[str, Any] | None = None,
    logger: StructuredLogger | None = None,
    recursion_limit: int = 50,
) -> AgentState:
    """Synchronous convenience wrapper around :func:`arun`."""
    return asyncio.run(arun(
        query, session, config=config, hardened=hardened, fixtures=fixtures,
        logger=logger, recursion_limit=recursion_limit,
    ))


__all__ = ["build_components", "build_execution_graph", "arun", "run"]
