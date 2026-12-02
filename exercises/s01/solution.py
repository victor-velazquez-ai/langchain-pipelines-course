"""Solución de referencia · sección 1."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel


class Classification(BaseModel):
    type: Literal["delay", "damage", "billing"]
    priority: Literal["low", "medium", "high"]


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            SystemMessage(
                "Clasifica la incidencia ficticia. Responde exactamente "
                "type=<delay|damage|billing>;priority=<low|medium|high>."
            ),
            HumanMessage("Envío premium con treinta horas de retraso."),
            AIMessage("type=delay;priority=high"),
            HumanMessage("La caja llegó rota, sin faltantes."),
            AIMessage("type=damage;priority=medium"),
            ("human", "{incident}"),
        ]
    )


def parse_classification(text: str) -> Classification:
    fields = {}
    for part in text.strip().lower().split(";"):
        key, separator, value = part.partition("=")
        if separator:
            fields[key.strip()] = value.strip()
    return Classification.model_validate(fields)


def classify_batch(model: Any, incidents: list[str]) -> list[Classification]:
    chain = build_prompt() | model | StrOutputParser()
    outputs = chain.batch(
        [{"incident": incident} for incident in incidents],
        config={"max_concurrency": 2},
    )
    return [parse_classification(output) for output in outputs]


def cache_probe(model: Any, incident: str) -> dict[str, Any]:
    messages = build_prompt().format_messages(incident=incident)
    set_llm_cache(InMemoryCache())
    try:
        before = getattr(model, "call_count", None)
        first = model.invoke(messages)
        after_first = getattr(model, "call_count", None)
        second = model.invoke(messages)
        after_second = getattr(model, "call_count", None)
    finally:
        set_llm_cache(None)
    return {
        "same_response": first.content == second.content,
        "calls_before": before,
        "calls_after_first": after_first,
        "calls_after_second": after_second,
        "cache_hit": after_first is not None and after_second == after_first,
    }


class CachedPriorityClassifier:
    """Ejercicio mínimo de caché con prioridades en español."""

    valid_priorities = {"baja", "media", "alta"}

    def __init__(self, model: Any) -> None:
        self.model = model
        self.cache: dict[str, str] = {}

    def classify(self, incident: str) -> str:
        if incident in self.cache:
            return self.cache[incident]
        response = self.model.invoke(incident)
        priority = str(response.content).strip().lower()
        if priority not in self.valid_priorities:
            raise ValueError(f"Prioridad inválida: {priority}")
        self.cache[incident] = priority
        return priority
