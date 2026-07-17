"""
utils.py -- Shared helpers for the evaluation layer.

Covers: structured logging, JSON/CSV IO, text normalisation/tokenisation,
lightweight cosine similarity over a bag-of-words vector (used by the offline
mock retriever and by fallback relevance metrics), and small functional
helpers. Intentionally dependency-light: pandas/numpy are imported lazily and
optionally so the core helpers work in a bare environment.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from config import CONFIG, LOGS_DIR


# --------------------------------------------------------------------------- #
# Logging                                                                      #
# --------------------------------------------------------------------------- #
def get_logger(name: str = "evaluation") -> logging.Logger:
    """Return a configured logger that writes to both stdout and a run log file.

    Idempotent: repeated calls with the same name reuse the existing handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOGS_DIR / "evaluation.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError:
        # Never let logging setup break an evaluation run.
        pass

    logger.propagate = False
    return logger


LOG = get_logger()


# --------------------------------------------------------------------------- #
# Time / IDs                                                                   #
# --------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp, used to stamp reports and manifests."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp_slug() -> str:
    """Filesystem-safe timestamp for report filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


# --------------------------------------------------------------------------- #
# IO                                                                          #
# --------------------------------------------------------------------------- #
def read_json(path: str | Path) -> Any:
    """Load a JSON file, raising a clear error if it is missing or malformed."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {p}: {exc}") from exc


def write_json(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` as pretty JSON, creating parent dirs. Returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    return p


def write_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write a list of dict rows to CSV. Falls back to the stdlib ``csv`` module
    when pandas is unavailable, so reports are always produced."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return p
    try:
        import pandas as pd  # noqa: WPS433 (optional dependency)

        pd.DataFrame(list(rows)).to_csv(p, index=False)
    except ImportError:
        import csv

        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with p.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return p


# --------------------------------------------------------------------------- #
# Text processing                                                             #
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small English stop-word set; kept local so no NLTK download is required.
STOP_WORDS: frozenset[str] = frozenset(
    """a an the and or of to in on for with without is are was were be been being
    this that these those it its as at by from into out up down over under again
    do does did done can could should would may might must shall will i you we they
    he she them us our your their my me his her not no yes if then than so such
    what which who whom how when where why""".split()
)


def normalise(text: str) -> str:
    """Lower-case and collapse whitespace -- the canonical form for comparisons."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    """Tokenise into alphanumeric lower-case tokens, optionally dropping stopwords."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


def cosine_bow(a: str, b: str) -> float:
    """Cosine similarity over bag-of-words counts. A cheap, deterministic proxy
    for embedding similarity used by the offline mock retriever and by fallback
    faithfulness/relevancy metrics when no embedding backend is available."""
    ca, cb = Counter(tokenize(a, drop_stopwords=True)), Counter(tokenize(b, drop_stopwords=True))
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[t] * cb[t] for t in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def jaccard(a: str, b: str) -> float:
    """Token-set Jaccard overlap in [0, 1]. Used to measure query diversity."""
    sa, sb = set(tokenize(a, drop_stopwords=True)), set(tokenize(b, drop_stopwords=True))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# --------------------------------------------------------------------------- #
# Numeric helpers                                                             #
# --------------------------------------------------------------------------- #
def safe_mean(values: Iterable[float]) -> float:
    """Mean that returns 0.0 for an empty iterable instead of raising."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def round_floats(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floats in nested dict/list structures for clean reports."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj


def print_banner(title: str) -> None:
    """Pretty section banner for notebook / console output."""
    line = "=" * max(60, len(title) + 8)
    print(f"\n{line}\n    {title}\n{line}")


__all__ = [
    "get_logger", "LOG", "utc_now_iso", "timestamp_slug",
    "read_json", "write_json", "write_csv",
    "normalise", "tokenize", "cosine_bow", "jaccard", "STOP_WORDS",
    "safe_mean", "round_floats", "print_banner", "CONFIG",
]
