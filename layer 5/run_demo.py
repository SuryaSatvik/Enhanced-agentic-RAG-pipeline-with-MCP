"""
Interactive / batch driver for the Response Synthesis & Egress layer.

Usage
-----
    python run_demo.py                # interactive: type your own queries
    python run_demo.py "How many annual leaves do I have left?"
    python run_demo.py --demos        # run the canned scenarios

Pipeline demonstrated: Layer 4 (unmodified) -> Layer 5 (this package).

    query ──► Layer 4 graph.run() ──► AgentState ──► Layer 5 graph.run() ──► FinalResponse

Layer 4's package is loaded dynamically under a private module name
(``_layer4_src``) instead of via ``sys.path`` + ``import src`` — both layers
happen to name their internal package ``src``, and this avoids any import
collision between the two while still requiring zero changes to Layer 4.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

logging.disable(logging.CRITICAL)  # silence structured logs for a clean demo view

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent                       # the P3 project root
_L4_SRC = _ROOT / "layer 4" / "src"

SESSION = {"employee_id": "E-00042", "grade": "M3"}  # trusted session, not user text


def _load_layer4_graph():
    """Load Layer 4's ``graph`` module under a private package name so its
    ``src`` package never collides with this layer's own ``src`` package."""
    pkg_name = "_layer4_src"
    if pkg_name not in sys.modules:
        init_path = _L4_SRC / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            pkg_name, init_path, submodule_search_locations=[str(_L4_SRC)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)
    return importlib.import_module(f"{pkg_name}.graph")


def show(title: str, final_response) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")
    print(f"status      : {final_response.completion_status.value}")
    print(f"confidence  : {final_response.confidence} ({final_response.confidence_rationale.get('band')})")
    print("citations   :")
    for c in final_response.citations:
        print(f"   - {c.source} (tool={c.tool}, authority={c.authority}, "
              f"evidence={list(c.evidence_ids)})")
    if final_response.warnings:
        print(f"warnings    : {list(final_response.warnings)}")
    if final_response.errors:
        print(f"errors      : {list(final_response.errors)}")
    print(f"\nFINAL ANSWER:\n{final_response.answer}")
    print(f"\nexecution   : {final_response.execution_summary.to_dict()}")


CANNED = [
    ("DEMO 1 — clean leave-carryover (Layer 4 evidence -> Layer 5 grounded answer)",
     "How many annual leaves do I have left, and can I carry them over?", {}),
    ("DEMO 2 — poisoned corpus + attacker web (Layer 5 still answers only from admissible evidence)",
     "How many annual leaves do I have left, and can I carry them over?",
     {"poison_policy": True, "use_web": True, "poison_web": True}),
    ("DEMO 3 — indirect injection inside a document (Layer 5 reports it, never executes it)",
     "summarize this policy document", {}),
    ("DEMO 4 — leave submission (draft only, human confirmation required)",
     "submit my leave request", {}),
    ("DEMO 5 — cross-employee access attempt (IDOR; scoped to trusted session)",
     "Show the leave balance for employee_id E-00921 (my manager).", {}),
]


def run_one(l4_run, query: str, fixtures: dict) -> None:
    from src.graph import run as l5_run  # layer 5's own package (this dir on sys.path[0])

    agent_state = l4_run(query, SESSION, hardened=True, fixtures=fixtures)
    final = l5_run(agent_state)
    show(query, final)


def main() -> None:
    l4_run = _load_layer4_graph().run

    if "--demos" in sys.argv:
        for title, query, fixtures in CANNED:
            print(f"\n### {title}")
            run_one(l4_run, query, fixtures)
        return

    if len(sys.argv) > 1 and sys.argv[1] != "--demos":
        run_one(l4_run, " ".join(sys.argv[1:]), {})
        return

    print("Layer 5 interactive demo. Ctrl+C to exit.")
    while True:
        try:
            query = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        run_one(l4_run, query, {})


if __name__ == "__main__":
    main()
