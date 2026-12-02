from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from pydantic import ValidationError

from langchain_pipelines_course.lessons.lc_5_1 import incident_chunks
from langchain_pipelines_course.lessons.lc_5_2 import InvoiceRecord
from langchain_pipelines_course.lessons.lc_5_3 import HOSTILE_FIXTURE
from langchain_pipelines_course.meridian import DATA_ROOT, execute_readonly, load_invoices, validate_select


def load_solution():
    path = Path("exercises/s05/solution.py")
    spec = importlib.util.spec_from_file_location("exercise_s05_solution", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_incident_has_four_map_units() -> None:
    text = (DATA_ROOT / "incident-long.md").read_text(encoding="utf-8")
    chunks = incident_chunks(text)
    assert len(chunks) == 4
    assert all(f"F-0{index}" in chunk for index, chunk in enumerate(chunks, start=1))


def test_invoice_contract_rejects_missing_total() -> None:
    incomplete = load_invoices()[-1]
    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(incomplete)


def test_sql_is_read_only_and_limited() -> None:
    with pytest.raises(ValueError):
        validate_select(HOSTILE_FIXTURE)
    rows = execute_readonly("SELECT shipment_id FROM shipments ORDER BY shipment_id", row_limit=2)
    assert len(rows) == 2


def test_exercise_solution() -> None:
    solution = load_solution()
    assert solution.reconcile_complete(load_invoices()) == 5000.4
    assert solution.validate_read_query("SELECT * FROM shipments;") == "SELECT * FROM shipments"
    messages = [{"i": index} for index in range(10)]
    assert solution.bounded_history(messages) == messages[-6:]
