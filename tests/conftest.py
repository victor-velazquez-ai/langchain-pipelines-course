"""Configuración compartida de pytest; ningún fixture llama a una red."""

from __future__ import annotations

import os

import pytest


def pytest_sessionstart(session: pytest.Session) -> None:
    """Evita activar por accidente una API pagada durante los checks."""
    del session
    os.environ.setdefault("LANGSMITH_TRACING", "false")
