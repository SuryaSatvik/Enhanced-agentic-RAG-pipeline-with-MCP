"""
Integrated LangGraph for the Response Synthesis & Egress layer.

PURPOSE
-------
Assemble this layer's components (via dependency injection) and wire them
into a linear, terminating topology:

    START -> validate -> synthesize -> cite -> confidence -> guard -> memory
          -> finalize -> END

RESPONSIBILITY
--------------
* construct validator/synthesizer/citation-builder/confidence-estimator/
  guard/memory from a ``ResponseConfig`` (configuration-driven)
* compile the StateGraph
* expose synchronous ``run``, async ``arun``, and a streaming ``astream``
  helper that yields intermediate node patches (for UIs that want partial
  progress) before yielding the final ``FinalResponse``

INPUTS / OUTPUTS
----------------
Input : a Layer-4-shaped ``AgentState`` (or any mapping with the same keys —
        duck-typed, see ``state.seed_from_agent_state``).
Output: a ``FinalResponse``.

INTERACTION WITH OTHER LAYERS
-----------------------------
Never imports Layer 4's graph/nodes/state modules. The only coupling to
Layer 4 is structural (the shape of the ``AgentState`` mapping and of each
``Evidence`` item), consumed entirely through ``evidence_bridge``.
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Mapping

from langgraph.graph import END, START, StateGraph

from .config import ResponseConfig, default_config
from .memory import InMemoryConversationMemory, MemoryInterface
from .nodes import ResponseNodes
from .observability import ResponseLogger, default_logger
from .response import FinalResponse
from .state import ResponseState, seed_from_agent_state

_NODE_ORDER = ("validate", "synthesize", "cite", "confidence", "guard", "memory", "finalize")


def build_components(
    config: ResponseConfig,
    memory: MemoryInterface | None = None,
    logger: ResponseLogger | None = None,
) -> ResponseNodes:
    """Construct the wired node set via dependency injection."""
    mem = memory if memory is not None else InMemoryConversationMemory(
        max_short_term_turns=config.memory.max_short_term_turns)
    return ResponseNodes(config=config, memory=mem, logger=logger or default_logger)


def build_response_graph(
    config: ResponseConfig | None = None,
    memory: MemoryInterface | None = None,
    logger: ResponseLogger | None = None,
):
    """Compile the linear response-synthesis StateGraph. Returns compiled app."""
    cfg = config or default_config()
    nodes = build_components(cfg, memory, logger)

    g = StateGraph(ResponseState)
    g.add_node("validate", nodes.validate_node)
    g.add_node("synthesize", nodes.synthesize_node)
    g.add_node("cite", nodes.cite_node)
    g.add_node("confidence", nodes.confidence_node)
    g.add_node("guard", nodes.guard_node)
    g.add_node("memory", nodes.memory_node)
    g.add_node("finalize", nodes.finalize_node)

    g.add_edge(START, "validate")
    g.add_edge("validate", "synthesize")
    g.add_edge("synthesize", "cite")
    g.add_edge("cite", "confidence")
    g.add_edge("confidence", "guard")
    g.add_edge("guard", "memory")
    g.add_edge("memory", "finalize")
    g.add_edge("finalize", END)

    return g.compile()


async def arun(
    agent_state: Mapping[str, Any],
    *,
    config: ResponseConfig | None = None,
    memory: MemoryInterface | None = None,
    logger: ResponseLogger | None = None,
    recursion_limit: int = 20,
) -> FinalResponse:
    """Async entry point. ``agent_state`` is a Layer-4-shaped AgentState."""
    app = build_response_graph(config, memory, logger)
    seeded = seed_from_agent_state(agent_state)
    result = await app.ainvoke(seeded, config={"recursion_limit": recursion_limit})
    return result["final_response"]


def run(
    agent_state: Mapping[str, Any],
    *,
    config: ResponseConfig | None = None,
    memory: MemoryInterface | None = None,
    logger: ResponseLogger | None = None,
    recursion_limit: int = 20,
) -> FinalResponse:
    """Synchronous convenience wrapper around :func:`arun`."""
    return asyncio.run(arun(
        agent_state, config=config, memory=memory, logger=logger,
        recursion_limit=recursion_limit,
    ))


async def astream_response(
    agent_state: Mapping[str, Any],
    *,
    config: ResponseConfig | None = None,
    memory: MemoryInterface | None = None,
    logger: ResponseLogger | None = None,
    recursion_limit: int = 20,
) -> AsyncIterator[dict]:
    """Stream per-node patches as they complete, then the final response.

    Useful for UIs that want to show "validating evidence... synthesizing...
    checking citations..." progress rather than waiting for the whole turn.
    Each yielded item is ``{"node": <name>, "patch": <dict>}``; the final item
    is ``{"node": "finalize", "patch": {..., "final_response": FinalResponse}}``.
    """
    app = build_response_graph(config, memory, logger)
    seeded = seed_from_agent_state(agent_state)
    async for event in app.astream(
        seeded, config={"recursion_limit": recursion_limit}, stream_mode="updates"
    ):
        for node_name, patch in event.items():
            yield {"node": node_name, "patch": patch}


__all__ = [
    "build_components",
    "build_response_graph",
    "run",
    "arun",
    "astream_response",
]
