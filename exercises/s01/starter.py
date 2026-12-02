"""Starter · clasificador con few-shot, batch y cache."""

from __future__ import annotations

from typing import Any


def build_prompt() -> Any:
    """Devuelve un ChatPromptTemplate con dos ejemplos como mensajes reales."""
    raise NotImplementedError("TODO: construye el prompt")


def classify_batch(model: Any, incidents: list[str]) -> list[Any]:
    """Clasifica tres entradas y valida tipo y prioridad."""
    raise NotImplementedError("TODO: usa batch con concurrencia acotada")


def cache_probe(model: Any, incident: str) -> dict[str, Any]:
    """Prueba un hit por ausencia de una segunda llamada y limpia el cache."""
    raise NotImplementedError("TODO: configura InMemoryCache")
