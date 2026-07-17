"""
config.py -- Centralised configuration for the Agentic RAG evaluation layer.

Every tunable knob lives here so nothing is hardcoded across the evaluation
modules. Values can be overridden from the environment (prefix ``EVAL_``) or by
mutating :data:`CONFIG` before running the notebook.

This module has **no** heavy dependencies so it can always be imported, even in
a minimal environment where the RAG stack or the evaluation frameworks are not
installed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
EVAL_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = EVAL_DIR.parent
SAMPLE_DATASET_DIR: Path = EVAL_DIR / "sample_dataset"
OUTPUT_DIR: Path = EVAL_DIR / "outputs"
REPORTS_DIR: Path = OUTPUT_DIR / "reports"
LOGS_DIR: Path = OUTPUT_DIR / "logs"
PLOTS_DIR: Path = OUTPUT_DIR / "plots"


def _env(name: str, default: Any) -> Any:
    """Read ``EVAL_<name>`` from the environment, coercing to the default's type."""
    raw = os.environ.get(f"EVAL_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        try:
            return int(raw)
        except ValueError:
            return default
    if isinstance(default, list):
        return [p.strip() for p in raw.split(",") if p.strip()]
    return raw


@dataclass
class EvalConfig:
    """Single source of truth for the evaluation run.

    Attributes are grouped by concern. Booleans act as feature flags so an
    experiment can enable/disable individual query-transformation strategies or
    end-to-end frameworks without touching code.
    """

    # ---- Core models / retrieval -------------------------------------- #
    EMBEDDING_MODEL: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "nomic-embed-text"))
    LLM: str = field(default_factory=lambda: _env("LLM", "llama3.2"))
    TOP_K: int = field(default_factory=lambda: _env("TOP_K", 5))
    K_VALUES: list[int] = field(default_factory=lambda: [1, 3, 5, 10])

    # ---- Data / IO ---------------------------------------------------- #
    DATASET_PATH: str = field(default_factory=lambda: _env("DATASET_PATH", str(SAMPLE_DATASET_DIR / "questions.json")))
    GROUND_TRUTH_PATH: str = field(default_factory=lambda: _env("GROUND_TRUTH_PATH", str(SAMPLE_DATASET_DIR / "ground_truth.json")))
    CORPUS_PATH: str = field(default_factory=lambda: _env("CORPUS_PATH", str(SAMPLE_DATASET_DIR / "corpus.json")))
    OUTPUT_PATH: str = field(default_factory=lambda: _env("OUTPUT_PATH", str(OUTPUT_DIR)))

    # ---- Execution mode ---------------------------------------------- #
    # "auto"   -> use the real pipeline if reachable, else fall back to mock.
    # "real"   -> require the real pipeline (raise a clear error if unavailable).
    # "mock"   -> always use the deterministic offline mock backend.
    EXECUTION_MODE: str = field(default_factory=lambda: _env("EXECUTION_MODE", "auto"))
    RANDOM_SEED: int = field(default_factory=lambda: _env("RANDOM_SEED", 42))

    # ---- End-to-end frameworks (feature flags) ----------------------- #
    USE_RAGAS: bool = field(default_factory=lambda: _env("USE_RAGAS", True))
    USE_TRULENS: bool = field(default_factory=lambda: _env("USE_TRULENS", True))
    USE_DEEPEVAL: bool = field(default_factory=lambda: _env("USE_DEEPEVAL", True))

    # ---- Query-transformation strategies (feature flags) ------------- #
    ENABLE_MULTIQUERY: bool = field(default_factory=lambda: _env("ENABLE_MULTIQUERY", True))
    ENABLE_STEPBACK: bool = field(default_factory=lambda: _env("ENABLE_STEPBACK", True))
    ENABLE_DECOMPOSITION: bool = field(default_factory=lambda: _env("ENABLE_DECOMPOSITION", True))
    ENABLE_HYDE: bool = field(default_factory=lambda: _env("ENABLE_HYDE", True))
    ENABLE_RAG_FUSION: bool = field(default_factory=lambda: _env("ENABLE_RAG_FUSION", True))

    # ---- Reporting --------------------------------------------------- #
    SAVE_PLOTS: bool = field(default_factory=lambda: _env("SAVE_PLOTS", True))
    PLOT_DPI: int = field(default_factory=lambda: _env("PLOT_DPI", 120))

    # ------------------------------------------------------------------ #
    def enabled_transformations(self) -> list[str]:
        """Return the list of query-transformation strategies currently enabled."""
        flags = {
            "multiquery": self.ENABLE_MULTIQUERY,
            "stepback": self.ENABLE_STEPBACK,
            "decomposition": self.ENABLE_DECOMPOSITION,
            "hyde": self.ENABLE_HYDE,
            "rag_fusion": self.ENABLE_RAG_FUSION,
        }
        return [name for name, on in flags.items() if on]

    def enabled_frameworks(self) -> list[str]:
        """Return the list of end-to-end frameworks currently enabled."""
        flags = {"ragas": self.USE_RAGAS, "trulens": self.USE_TRULENS, "deepeval": self.USE_DEEPEVAL}
        return [name for name, on in flags.items() if on]

    def ensure_dirs(self) -> None:
        """Create every output directory. Safe to call repeatedly."""
        for d in (OUTPUT_DIR, REPORTS_DIR, LOGS_DIR, PLOTS_DIR):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable snapshot of the config (for reproducibility manifests)."""
        return asdict(self)


# The singleton the notebook and modules import. Mutate before running to
# customise an experiment, e.g. ``CONFIG.TOP_K = 8``.
CONFIG = EvalConfig()

__all__ = [
    "CONFIG", "EvalConfig", "EVAL_DIR", "PROJECT_ROOT", "SAMPLE_DATASET_DIR",
    "OUTPUT_DIR", "REPORTS_DIR", "LOGS_DIR", "PLOTS_DIR",
]
