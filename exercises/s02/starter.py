"""Starter · enriquecimiento, routing y tolerancia a fallos."""

from __future__ import annotations

from typing import Any, Callable


def build_enrichment() -> Any:
    raise NotImplementedError("TODO: combina Parallel y Passthrough.assign")


def build_router() -> Any:
    raise NotImplementedError("TODO: implementa cuatro ramas explícitas")


def build_resilient_delivery(fallback: Callable[[dict[str, Any]], Any]) -> Any:
    raise NotImplementedError("TODO: limita retry y agrega fallback/config")
