"""Application configuration.

All runtime configuration is expressed as a single, immutable, strongly-typed
:class:`Settings` object loaded from environment variables (and an optional
``.env`` file) via *pydantic-settings*.

Design rules:

* **One settings object, injected — never imported ad hoc.** Modules receive
  ``Settings`` through dependency injection (:func:`app.dependencies.get_settings`)
  rather than reaching for a module-level global. This keeps the layer testable
  (tests override the provider) and free of hidden global state.
* **Forward-compatible namespaces.** Configuration for components owned by *later*
  layers (Redis, PostgreSQL, the agent transport, OIDC) is declared here behind
  optional fields so the wiring exists before the implementations do. Nothing in
  this layer reads them yet; they document the seams.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["local", "dev", "staging", "production"]


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Values are read from environment variables. The ``APP_`` prefix namespaces
    them so they don't collide with unrelated process environment variables
    (e.g. ``APP_ENVIRONMENT``, ``APP_LOG_LEVEL``).
    """

    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ----- Service identity -------------------------------------------------
    app_name: str = Field(default="agentic-rag-access-plane")
    environment: Environment = Field(default="local")
    debug: bool = Field(default=False)

    # ----- HTTP server ------------------------------------------------------
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)

    # ----- Observability ----------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    json_logs: bool = Field(
        default=False,
        description="Emit structured JSON logs (recommended in production).",
    )

    # ----- CORS / security headers (middleware reads these) -----------------
    cors_allow_origins: list[str] = Field(default_factory=lambda: ["*"])
    cors_allow_credentials: bool = Field(default=True)

    # ----- Session management ----------------------------------------------
    session_ttl_seconds: int = Field(
        default=60 * 60,
        ge=1,
        description="Idle lifetime of an in-memory session before eviction.",
    )

    # ----- Request limits ---------------------------------------------------
    request_timeout_seconds: float = Field(default=60.0, gt=0)

    # ===== Forward-looking seams (owned by later layers; unused here) =======
    # Declared now so deployment manifests and DI providers are stable.
    agent_backend_url: str | None = Field(
        default=None,
        description="Transport endpoint of the Agent Orchestrator (later layer).",
    )
    redis_url: str | None = Field(default=None, description="Reserved for cache layer.")
    database_url: str | None = Field(
        default=None, description="Reserved for persistence layer."
    )
    oidc_issuer_url: str | None = Field(
        default=None, description="Reserved for the auth gateway (OIDC/OAuth2)."
    )
    otel_exporter_endpoint: str | None = Field(
        default=None, description="Reserved for OpenTelemetry export."
    )

    @property
    def is_production(self) -> bool:
        """True when running in the production environment."""
        return self.environment == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance.

    Cached so configuration is parsed exactly once. Tests clear the cache (or
    override the FastAPI dependency) to inject alternative settings.
    """
    return Settings()
