"""
Layer-3 interoperability bridge.

PURPOSE
-------
Layer 4 (Action Execution & Observation) must *reuse*, never duplicate, the
trust contract and the mock MCP backends that Layer 3 already defines. Because
the sibling package lives in a directory whose name contains a space
(``layer 3/src``) it cannot be imported with a normal ``import`` statement, so
this module loads it deterministically by file path under a synthetic package
(so Layer 3's own relative imports keep working) and re-exports the symbols
Layer 4 depends on.

RESPONSIBILITY
--------------
* Locate ``layer 3/src`` relative to this file.
* Import Layer 3's ``trust`` and ``mock_mcp`` modules *without copying code*.
* Re-export the public trust primitives so the rest of Layer 4 can simply do
  ``from .compat import Trusted, Untrusted, AUTHORITY, scan_for_injection``.

INTERACTION WITH OTHER LAYERS
-----------------------------
Layer 4 owns *execution*; the trust types and authority ranking are owned by
Layer 3. By importing them here we guarantee a single source of truth for the
COMMAND/DATA model across the whole stack — extending the architecture rather
than forking it.

FUTURE EXTENSIBILITY
--------------------
If the project is ever repackaged so the layers become a proper namespace
package, only this module changes; every other Layer 4 module imports the trust
primitives *through* it.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

# layer 4/src/compat.py -> parents[2] == project root that holds "layer 3".
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LAYER3_SRC = _PROJECT_ROOT / "layer 3" / "src"
_PKG = "layer3_pkg"  # synthetic package name for Layer 3's src

if not _LAYER3_SRC.exists():  # pragma: no cover - environment guard
    raise ImportError(
        f"Layer 3 source not found at {_LAYER3_SRC!s}; Layer 4 builds on Layer 3."
    )


def _ensure_package() -> None:
    """Register a synthetic package so Layer 3's relative imports resolve."""
    if _PKG in sys.modules:
        return
    pkg = ModuleType(_PKG)
    pkg.__path__ = [str(_LAYER3_SRC)]  # type: ignore[attr-defined]
    pkg.__package__ = _PKG
    sys.modules[_PKG] = pkg


def load_layer3(submodule: str) -> ModuleType:
    """
    Import a Layer 3 ``src`` submodule (e.g. ``trust``) under the synthetic
    package so its ``from .trust import ...`` relative imports work, without
    touching Layer 3 on disk. Cached in ``sys.modules``.
    """
    _ensure_package()
    full = f"{_PKG}.{submodule}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, _LAYER3_SRC / f"{submodule}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load Layer 3 module {submodule!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


# Load Layer 3 trust + backends within the synthetic package.
_trust = load_layer3("trust")
_mock_mcp = load_layer3("mock_mcp")

# --- Re-exported trust primitives (single source of truth) ------------------
Trusted = _trust.Trusted
Untrusted = _trust.Untrusted
TrustViolation = _trust.TrustViolation
AUTHORITY = _trust.AUTHORITY
ENTITLEMENT_MIN_AUTHORITY = _trust.ENTITLEMENT_MIN_AUTHORITY
scan_for_injection = _trust.scan_for_injection
require_trusted = _trust.require_trusted

# --- Re-exported backends used by the in-memory transport -------------------
MockMCP = _mock_mcp.MockMCP

__all__ = [
    "Trusted",
    "Untrusted",
    "TrustViolation",
    "AUTHORITY",
    "ENTITLEMENT_MIN_AUTHORITY",
    "scan_for_injection",
    "require_trusted",
    "MockMCP",
    "load_layer3",
]
