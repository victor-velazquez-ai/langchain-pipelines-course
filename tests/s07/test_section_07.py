from __future__ import annotations

from exercises.s07.solution import migrated_request
from langchain_pipelines_course.lessons.lc_7_1 import (
    LEGACY_PATH,
    current_equivalent,
    scan_current_source,
    scan_text,
)


def test_controlled_fixture_is_detected() -> None:
    findings = scan_text(LEGACY_PATH.read_text(encoding="utf-8"), LEGACY_PATH.name)
    assert {item["rule"] for item in findings} >= {
        "legacy_chain_import",
        "legacy_schema_import",
        "legacy_chain_class",
        "legacy_run_method",
    }


def test_current_source_has_zero_forbidden_patterns() -> None:
    assert scan_current_source() == []


def test_current_equivalent_executes_with_invoke() -> None:
    output = current_equivalent("MEX-1842")
    assert output["message_type"] == "human"
    assert "MEX-1842" in output["content"]
    exercise = migrated_request("MEX-1842")
    assert exercise["shipment_id"] == "MEX-1842"
    assert exercise["operation"] == "invoke"
