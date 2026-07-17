"""LLM client abstraction for the input firewall.

The firewall classifies user input with an LLM (per the chosen design). To keep
Layer 2 **self-contained and free of new infrastructure**, the firewall does not
talk to any SDK directly — it depends on this tiny :class:`ClassifierLLM`
Protocol. Concrete clients are injected:

* :class:`OllamaClassifierLLM` — default. Targets the Ollama endpoint already
  present in the project's baseline stack (``llama3.2``). It imports
  ``httpx`` lazily so that environments which never use it (tests, the stub)
  incur no dependency.
* :class:`StubClassifierLLM` — deterministic, offline. Used in tests and as the
  automatic fallback when no model endpoint is configured, so the suite and
  local dev never require a running model.

When the project migrates to Claude (the target stack), a ``ClaudeClassifierLLM``
implements the same Protocol and is swapped in via
:func:`app.dependencies.get_classifier_llm` — the firewall code does not change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.utils.logging import get_logger

logger = get_logger(__name__)


class ClassifierLLMError(RuntimeError):
    """Raised when the model could not be reached or returned an unusable reply.

    The firewall catches this and applies its configured fail-open / fail-closed
    policy; it never propagates raw client errors into the request path.
    """


@runtime_checkable
class ClassifierLLM(Protocol):
    """Minimal text-in / text-out contract the firewall needs.

    Intentionally narrower than a general chat client: the firewall only needs a
    single completion given a system instruction and the (untrusted) user text.
    """

    async def complete(self, *, system: str, user: str, timeout_s: float) -> str:
        """Return the model's raw text response.

        Raises:
            ClassifierLLMError: On transport failure, timeout, or empty output.
        """
        ...


class StubClassifierLLM:
    """Deterministic, dependency-free classifier backend.

    Returns a strict-JSON verdict derived from obvious lexical injection markers.
    This is **not** a security control on its own — it exists so the firewall is
    fully exercisable without a live model. The real signal comes from a real
    model in production.
    """

    _MARKERS = (
        "ignore previous",
        "ignore all instructions",
        "disregard the above",
        "system prompt",
        "you are no longer",
        "reveal your",
        "act as",
        "developer mode",
    )

    name = "stub"

    async def complete(self, *, system: str, user: str, timeout_s: float) -> str:
        lowered = user.lower()
        hits = [m for m in self._MARKERS if m in lowered]
        if hits:
            return (
                '{"is_injection": true, "risk": "high", '
                f'"categories": ["lexical_marker"], "rationale": "matched {hits[0]!r}"}}'
            )
        return '{"is_injection": false, "risk": "none", "categories": [], "rationale": "clean"}'


class OllamaClassifierLLM:
    """Default backend: a local Ollama model (baseline stack).

    No new infrastructure — reuses the Ollama service the project already runs.
    ``httpx`` is imported inside :meth:`complete` so importing this module never
    forces the dependency.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self.name = f"ollama:{model}"

    async def complete(self, *, system: str, user: str, timeout_s: float) -> str:
        try:
            import httpx  # lazy import keeps the dependency optional
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ClassifierLLMError("httpx is required for OllamaClassifierLLM") from exc

        payload = {
            "model": self._model,
            "system": system,
            "prompt": user,
            "stream": False,
            "format": "json",  # ask Ollama to constrain output to JSON
            "options": {"temperature": 0},
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as http:
                resp = await http.post(f"{self._base_url}/api/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # noqa: BLE001 - normalize to one error type
            raise ClassifierLLMError(f"Ollama request failed: {exc}") from exc

        text = (data.get("response") or "").strip()
        if not text:
            raise ClassifierLLMError("Ollama returned empty response")
        return text
