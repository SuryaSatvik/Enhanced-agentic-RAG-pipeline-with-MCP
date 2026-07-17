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
  optional fields so the wiring exists before the implementations do.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["local", "dev", "staging", "production"]


class Settings(BaseSettings):
    """Strongly-typed application settings."""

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

    # ===== Layer 2 — Gateway & Security Plane ===============================
    # All security controls are feature-flagged and tunable from the
    # environment so policy can change without a redeploy of code.
    security_enabled: bool = Field(
        default=True,
        description="Master switch for the Layer 2 security gateway.",
    )

    # Rate limiting (per authenticated principal).
    rate_limit_capacity: int = Field(
        default=30, ge=1, description="Max burst of requests per principal."
    )
    rate_limit_refill_per_second: float = Field(
        default=0.5, gt=0, description="Sustained requests/sec per principal."
    )

    # Input firewall (prompt-injection classifier).
    firewall_enabled: bool = Field(default=True)
    firewall_fail_closed: bool = Field(
        default=False,
        description="If true, block when the classifier is unavailable; "
        "if false, allow-but-flag (fail-open).",
    )
    firewall_timeout_seconds: float = Field(default=4.0, gt=0)
    firewall_block_risk: Literal["low", "medium", "high"] = Field(
        default="high",
        description="Minimum classifier risk band that hard-blocks a request.",
    )
    classifier_model: str = Field(
        default="llama3.2",
        description="Model id for the LLM-backed injection classifier.",
    )
    classifier_base_url: str | None = Field(
        default=None,
        description="Endpoint for the classifier model (e.g. Ollama). When "
        "unset, a deterministic offline stub is used so no model is required.",
    )

    # Audit.
    audit_allow_decisions: bool = Field(
        default=False,
        description="Also audit successfully-allowed requests (noisier).",
    )

    # ===== Forward-looking seams (owned by later layers; unused here) =======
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
    """Return a process-wide cached :class:`Settings` instance."""
    return Settings()
