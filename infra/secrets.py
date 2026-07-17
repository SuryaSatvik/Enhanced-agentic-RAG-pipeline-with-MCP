"""
Secrets manager — narrow interface standing in for a real KMS/Vault.

PURPOSE
-------
No component anywhere in the stack should read ``os.environ`` (or a hardcoded
literal) directly for anything credential-shaped. This module is the single
place secrets are resolved from, so swapping the backend (AWS KMS, HashiCorp
Vault, Azure Key Vault) later touches one file, not every call site.

RESPONSIBILITY
--------------
* resolve a named secret from the environment (default backend) with an
  optional fallback default
* redact secret values from ``repr``/logging automatically
* never raise on a missing secret unless the caller explicitly requires it

INTERACTION WITH OTHER LAYERS
------------------------------
Consumed by ``integration/full_pipeline.py`` (e.g. an HMAC signing key stand-in
for request-integrity checks) and available to any layer without creating a
dependency in the other direction — layers never import each other through
this module, only this shared, layer-agnostic one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


class SecretNotFoundError(KeyError):
    """Raised only when a secret is explicitly marked required."""


@dataclass(frozen=True)
class Secret:
    """A resolved secret value that never prints itself in clear text."""

    name: str
    _value: str

    def reveal(self) -> str:
        """Explicit, deliberate access to the raw value -- never via repr/str."""
        return self._value

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"Secret(name={self.name!r}, value=***redacted***)"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.__repr__()


class SecretsManager:
    """Environment-backed secrets resolver (a local KMS/Vault stand-in).

    Swappable: pass a different ``source`` mapping (or subclass and override
    ``_lookup``) to point this at a real secrets backend without touching any
    call site.
    """

    def __init__(self, source: dict[str, str] | None = None, prefix: str = "APP_SECRET_") -> None:
        self._source = source
        self._prefix = prefix
        self._cache: dict[str, Secret] = {}

    def get(self, name: str, default: str | None = None, required: bool = False) -> Secret | None:
        if name in self._cache:
            return self._cache[name]

        value = self._lookup(name)
        if value is None:
            value = default
        if value is None:
            if required:
                raise SecretNotFoundError(name)
            return None

        secret = Secret(name=name, _value=value)
        self._cache[name] = secret
        return secret

    def _lookup(self, name: str) -> str | None:
        key = f"{self._prefix}{name.upper()}"
        if self._source is not None:
            return self._source.get(key, self._source.get(name))
        return os.environ.get(key)


default_secrets = SecretsManager()

__all__ = ["Secret", "SecretsManager", "SecretNotFoundError", "default_secrets"]
