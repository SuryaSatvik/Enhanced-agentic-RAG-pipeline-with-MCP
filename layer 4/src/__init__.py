"""
Layer 4 — Action Execution & Observation Layer.

This package executes the tool decisions made by the Reasoning layer (Layer 3),
turns every tool response into trusted, provenance-tagged DATA Evidence, updates
the agent state under controlled transitions, and decides (CONTINUE/STOP)
whether another reasoning iteration should run. It does NOT reason, never selects
tools, and never lets a raw tool response reach the model.

Public surface
--------------
* ``run`` / ``arun``            — execute the integrated graph end-to-end
* ``build_execution_graph``     — compile the LangGraph app + registry
* ``ActionExecutor``            — async executor (retries/timeouts/parallel)
* ``ObservationProcessor``      — raw outcome → Evidence
* ``ContinuationChecker``       — CONTINUE/STOP decision
* ``ToolRegistry`` / config     — configuration-driven, hot-swappable servers
* ``Evidence`` / ``AgentState`` — core data model
"""
from __future__ import annotations

from .actions import ActionOutcome, ActionRequest, RawToolResult, ResultItem
from .config import LayerConfig, default_config
from .context import CallContext
from .continuation import ContinuationChecker, ContinuationDecision, GraphDecision
from .evidence import Evidence
from .executor import ActionExecutor
from .graph import arun, build_components, build_execution_graph, run
from .metrics import ExecutionMetrics, ExecutionStatus, Provenance, TrustLevel
from .observation import DefaultSanitizer, ObservationProcessor, Sanitizer
from .registry import SchemaValidationError, ToolRegistry, UnknownToolError
from .state import AgentState, StateTransition, initial_execution_state

__all__ = [
    "run",
    "arun",
    "build_execution_graph",
    "build_components",
    "ActionExecutor",
    "ObservationProcessor",
    "Sanitizer",
    "DefaultSanitizer",
    "ContinuationChecker",
    "ContinuationDecision",
    "GraphDecision",
    "ToolRegistry",
    "SchemaValidationError",
    "UnknownToolError",
    "Evidence",
    "AgentState",
    "StateTransition",
    "initial_execution_state",
    "ActionRequest",
    "ActionOutcome",
    "RawToolResult",
    "ResultItem",
    "CallContext",
    "ExecutionMetrics",
    "ExecutionStatus",
    "Provenance",
    "TrustLevel",
    "LayerConfig",
    "default_config",
]
