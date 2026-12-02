"""lc-7-1 · Scanner de patrones clásicos y equivalente Runnable actual."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for
from langchain_pipelines_course.meridian import REPO_ROOT

LESSON_ID = "lc-7-1"
LEGACY_PATH = REPO_ROOT / "data" / "legacy" / "legacy_chain.py.txt"

# Las cadenas se componen para que el scanner pueda inspeccionar su propio archivo.
RULES = {
    "legacy_chain_import": re.compile(r"from\s+langchain\." + r"chains\s+import"),
    "legacy_schema_import": re.compile(r"from\s+langchain\." + r"schema\s+import"),
    "legacy_chain_class": re.compile(r"\bLLM" + r"Chain\b"),
    "legacy_run_method": re.compile(r"\bcadena\." + r"run\s*\("),
    "legacy_agent_factory": re.compile(r"\binitialize_" + r"agent\b"),
    "legacy_agent_executor": re.compile(r"\bAgent" + r"Executor\b"),
}

MIGRATIONS = {
    "legacy_chain_import": "LCEL con prompt | model | parser",
    "legacy_schema_import": "langchain_core.messages",
    "legacy_chain_class": "RunnableSequence creado con el operador |",
    "legacy_run_method": "invoke, stream o batch",
    "legacy_agent_factory": "langchain.agents.create_agent",
    "legacy_agent_executor": "langchain.agents.create_agent",
}


def scan_text(text: str, source: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for rule, pattern in RULES.items():
            if pattern.search(line):
                findings.append(
                    {
                        "source": source,
                        "line": line_number,
                        "rule": rule,
                        "replacement": MIGRATIONS[rule],
                    }
                )
    return findings


def scan_current_source() -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    source_root = REPO_ROOT / "src"
    for path in sorted(source_root.rglob("*.py")):
        relative = path.relative_to(REPO_ROOT).as_posix()
        findings.extend(scan_text(path.read_text(encoding="utf-8"), relative))
    return findings


def current_equivalent(shipment_id: str) -> dict[str, Any]:
    """Ejecuta una frontera LCEL actual sin fingir una respuesta de modelo."""
    prompt = ChatPromptTemplate.from_messages(
        [("human", "Consulta el estado confirmado del envío {shipment_id}.")]
    )
    pipeline = prompt | RunnableLambda(
        lambda prompt_value: {
            "message_type": prompt_value.to_messages()[0].type,
            "content": prompt_value.to_messages()[0].content,
            "next_operation": "model.invoke(messages)",
        }
    )
    return pipeline.invoke({"shipment_id": shipment_id})


def main() -> None:
    args = parser_for(LESSON_ID, provider=False).parse_args()
    legacy_text = LEGACY_PATH.read_text(encoding="utf-8")
    legacy_findings = scan_text(
        legacy_text,
        LEGACY_PATH.relative_to(REPO_ROOT).as_posix(),
    )
    current_findings = scan_current_source()
    result = {
        "controlled_legacy_file": LEGACY_PATH.relative_to(REPO_ROOT).as_posix(),
        "legacy_findings": legacy_findings,
        "legacy_finding_count": len(legacy_findings),
        "current_equivalent_output": current_equivalent("MEX-1842"),
        "current_source_forbidden_findings": current_findings,
        "current_source_clean": not current_findings,
        "migration_rule": "la tabla orienta; los tests y la referencia fijada cierran la migración",
    }
    usage = {
        "provider": "none",
        "call_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "metrics_narratable_as_api": True,
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_7_1"
        + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        "none",
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=[LEGACY_PATH],
        parameters={"model_calls": 0, "rules": len(RULES)},
    )


if __name__ == "__main__":
    main()
