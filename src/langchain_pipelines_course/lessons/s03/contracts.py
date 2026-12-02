"""Contratos Pydantic y reparación acotada de la sección 3."""

from __future__ import annotations

import time
from datetime import date
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import LLMResult
from pydantic import BaseModel, Field, ValidationError, model_validator

from ...budget import UsageLedger
from ...lesson_utils import text_content


class ShipmentException(BaseModel):
    """Excepción logística validada, independiente del proveedor."""

    shipment_id: str = Field(pattern=r"^MEX-\d{4}$", description="ID del envío")
    exception_type: Literal["damage", "delay", "billing"]
    priority: Literal["low", "medium", "high"]
    reported_at: date
    affected_items: list[str] = Field(min_length=1)
    summary: str = Field(min_length=20, max_length=240)
    requires_escalation: bool


class DamageExceptionDraft(ShipmentException):
    """Primer borrador: el fixture declara prioridad alta de forma explícita."""

    exception_type: Literal["damage"]
    priority: Literal["high"]
    summary: str = Field(min_length=20, max_length=700)


class BusinessShipmentException(DamageExceptionDraft):
    """Contrato final con una regla que no está en el borrador inicial."""

    summary: str = Field(min_length=20, max_length=240)
    escalation_reason: str | None = Field(
        default=None,
        min_length=15,
        description="Motivo concreto; obligatorio cuando la prioridad es alta.",
    )

    @model_validator(mode="after")
    def high_priority_has_reason(self) -> "BusinessShipmentException":
        if self.priority == "high" and not self.escalation_reason:
            raise ValueError("priority=high requiere escalation_reason")
        return self


class MessageCollector(BaseCallbackHandler):
    """Conserva mensajes reales para registrar uso sin exponer ``include_raw``."""

    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        del kwargs
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is not None:
                    self.messages.append(message)


def invoke_structured(
    runnable: Any,
    prompt: str,
    ledger: UsageLedger,
    label: str,
) -> Any:
    """Invoca salida estructurada y registra el mensaje oculto por el parser."""

    collector = MessageCollector()
    started = time.perf_counter()
    value = runnable.invoke(prompt, config={"callbacks": [collector]})
    elapsed = time.perf_counter() - started
    if collector.messages:
        for index, message in enumerate(collector.messages):
            ledger.record(label, message, elapsed if index == 0 else 0.0)
    else:
        # Algunos adaptadores no propagan el mensaje al callback. La llamada
        # sigue registrada, pero los tokens se declaran como no disponibles.
        ledger.record(label, AIMessage(content=""), elapsed)
    return value


def raw_message_record(message: Any) -> dict[str, Any] | None:
    """Serializa solo los campos observables que importan en la lección."""

    if message is None:
        return None
    return {
        "message_type": type(message).__name__,
        "content": text_content(message),
        "tool_calls": getattr(message, "tool_calls", []),
        "usage_metadata": getattr(message, "usage_metadata", None),
    }


def validation_error_record(error: Exception | None) -> dict[str, Any] | None:
    if error is None:
        return None
    detail: Any = str(error)
    if isinstance(error, ValidationError):
        detail = error.errors(include_url=False)
    return {"error_type": type(error).__name__, "detail": detail}


def extract_with_one_repair(
    model: Any,
    email: str,
    ledger: UsageLedger,
) -> dict[str, Any]:
    """Provoca una regla de negocio real y permite exactamente una reparación."""

    first_prompt = f"""Los datos son ficticios. Extrae fielmente el correo como
ShipmentException. La prioridad indicada por operaciones es high. Devuelve los
datos del caso, nunca el JSON Schema. Resume el incidente en menos de 180 caracteres.

CORREO:
{email}"""
    first_runner = model.with_structured_output(
        ShipmentException,
        method="json_schema",
        include_raw=True,
    )
    started = time.perf_counter()
    first = first_runner.invoke(first_prompt)
    first_elapsed = time.perf_counter() - started
    first_raw = first.get("raw")
    ledger.record("primer_intento", first_raw or AIMessage(content=""), first_elapsed)

    draft = first.get("parsed")
    provider_error = first.get("parsing_error")
    business_error: ValidationError | None = None
    if draft is not None:
        try:
            BusinessShipmentException.model_validate(draft.model_dump())
        except ValidationError as error:
            business_error = error

    concrete_error: Exception | None = business_error or provider_error
    if concrete_error is None:
        raise AssertionError("El fixture debía activar la regla de negocio.")

    previous = draft.model_dump_json(indent=2) if draft is not None else text_content(first_raw)
    repair_prompt = f"""Los datos son ficticios. Corrige una sola vez el borrador.
No cambies los hechos. Agrega un motivo de escalamiento fundado en el correo y
devuelve BusinessShipmentException.

ERROR CONCRETO:
{concrete_error}

BORRADOR:
{previous}

CORREO:
{email}"""
    repair_runner = model.with_structured_output(
        BusinessShipmentException,
        method="json_schema",
        include_raw=True,
    )
    started = time.perf_counter()
    repair = repair_runner.invoke(repair_prompt)
    repair_elapsed = time.perf_counter() - started
    repair_raw = repair.get("raw")
    ledger.record("reparacion_unica", repair_raw or AIMessage(content=""), repair_elapsed)

    repaired = repair.get("parsed")
    repair_error = repair.get("parsing_error")
    return {
        "first_attempt": {
            "raw": raw_message_record(first_raw),
            "parsed": draft.model_dump(mode="json") if draft is not None else None,
            "provider_parsing_error": validation_error_record(provider_error),
            "business_validation_error": validation_error_record(business_error),
        },
        "repair": {
            "raw": raw_message_record(repair_raw),
            "parsed": repaired.model_dump(mode="json") if repaired is not None else None,
            "parsing_error": validation_error_record(repair_error),
        },
        "repair_attempts": 1,
        "final_valid": repaired is not None and repair_error is None,
    }
