"""Shared pytest fixtures.

Demonstrates the testability the DI design buys us: the whole app is built from
:func:`create_app`, and any dependency can be overridden via
``app.dependency_overrides`` without monkeypatching internals.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings


@pytest.fixture()
def settings() -> Settings:
    return Settings(environment="local", app_name="test-access-plane")


@pytest.fixture()
def app(settings: Settings):
    return create_app(settings)


@pytest.fixture()
def client(app) -> TestClient:
    return TestClient(app)
