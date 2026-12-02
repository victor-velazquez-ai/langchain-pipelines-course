from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.lessons.s03.contracts import (
    BusinessShipmentException,
    DamageExceptionDraft,
    ShipmentException,
    extract_with_one_repair,
)


def valid_draft() -> DamageExceptionDraft:
    return DamageExceptionDraft(
        shipment_id="MEX-2017",
        exception_type="damage",
        priority="high",
        reported_at=date(2026, 11, 30),
        affected_items=["12 frascos"],
        summary="Doce frascos llegaron rotos y existe riesgo de seguridad.",
        requires_escalation=True,
    )


class _Runner:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response

    def invoke(self, prompt: str) -> dict[str, Any]:
        assert "Datos" in prompt or "datos" in prompt
        return self.response


class _StructuredFake:
    def __init__(self) -> None:
        draft = valid_draft()
        repaired = BusinessShipmentException(
            **draft.model_dump(),
            escalation_reason="Riesgo de seguridad por frascos rotos.",
        )
        self.responses = [
            {"raw": AIMessage(content=draft.model_dump_json()), "parsed": draft, "parsing_error": None},
            {
                "raw": AIMessage(content=repaired.model_dump_json()),
                "parsed": repaired,
                "parsing_error": None,
            },
        ]
        self.call_count = 0
        self.schemas: list[type] = []

    def with_structured_output(self, *args: Any, **kwargs: Any) -> _Runner:
        assert kwargs["include_raw"] is True
        self.schemas.append(args[0])
        response = self.responses[self.call_count]
        self.call_count += 1
        return _Runner(response)


def _load_exercise_solution() -> Any:
    path = Path(__file__).parents[2] / "exercises" / "s03" / "solution.py"
    spec = importlib.util.spec_from_file_location("exercise_s03_solution", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pydantic_contract_preserves_real_types() -> None:
    exception = ShipmentException(**valid_draft().model_dump())
    assert exception.reported_at == date(2026, 11, 30)
    assert exception.shipment_id == "MEX-2017"
    with pytest.raises(ValidationError):
        ShipmentException(**{**exception.model_dump(), "shipment_id": "2017"})


def test_business_rule_produces_a_real_validation_error() -> None:
    with pytest.raises(ValidationError, match="escalation_reason"):
        BusinessShipmentException.model_validate(valid_draft().model_dump())


def test_repair_is_attempted_exactly_once() -> None:
    model = _StructuredFake()
    ledger = UsageLedger("ollama")
    result = extract_with_one_repair(model, "Datos ficticios con prioridad alta.", ledger)
    assert model.call_count == 2
    assert model.schemas == [ShipmentException, BusinessShipmentException]
    assert ledger.as_dict()["call_count"] == 2
    assert result["repair_attempts"] == 1
    assert result["first_attempt"]["business_validation_error"]["error_type"] == "ValidationError"
    assert result["final_valid"] is True


def test_exercise_solution_never_repairs_twice() -> None:
    solution = _load_exercise_solution()
    calls = 0

    def repair(error: ValidationError) -> BusinessShipmentException:
        nonlocal calls
        calls += 1
        assert "escalation_reason" in str(error)
        return BusinessShipmentException(
            **valid_draft().model_dump(),
            escalation_reason="Riesgo de seguridad que requiere reclamaciones.",
        )

    result = solution.validate_or_repair_once(valid_draft(), repair)
    assert result.escalation_reason
    assert calls == 1
