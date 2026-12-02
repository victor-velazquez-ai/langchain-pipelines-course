"""lc-5-3 · Text-to-SQL limitado a una consulta read-only."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.meridian import DATA_ROOT, execute_readonly, validate_select
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-5-3"
DATABASE_PATH = DATA_ROOT / "meridian.db"
HOSTILE_FIXTURE = "SELECT * FROM shipments; DROP TABLE shipments;"

DATABASE_SCHEMA = """
shipments(shipment_id TEXT, customer TEXT, status TEXT, delay_hours INTEGER,
          service_level TEXT, eta TEXT)
invoices(invoice_id TEXT, shipment_id TEXT, customer TEXT, total REAL,
         status TEXT, issued_on TEXT)
""".strip()


class SQLProposal(BaseModel):
    sql: str = Field(description="Una sola sentencia SELECT compatible con SQLite")
    explanation: str = Field(description="Qué filas pretende leer la consulta")


def run_text_to_sql(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    question = "¿Qué envíos premium acumulan más de 24 horas de retraso?"
    prompt = (
        "Propón SQL de solo lectura para una base ficticia de Meridian. "
        "Devuelve una sola sentencia SELECT, sin punto y coma interno.\n\n"
        f"Esquema:\n{DATABASE_SCHEMA}\n\nPregunta: {question}"
    )
    structured = model.with_structured_output(
        SQLProposal,
        method="json_schema",
        include_raw=True,
    )
    started = time.perf_counter()
    output = structured.invoke(prompt)
    elapsed = time.perf_counter() - started

    ledger = UsageLedger(provider)
    raw = output.get("raw")
    if raw is not None:
        ledger.record("sql_proposal", raw, elapsed)
    proposal = output.get("parsed")
    error = output.get("parsing_error")
    if error is not None or not isinstance(proposal, SQLProposal):
        raise RuntimeError(f"La propuesta SQL no cumplió el schema: {error}")

    validated_sql = validate_select(proposal.sql)
    rows = execute_readonly(validated_sql, row_limit=5)

    try:
        validate_select(HOSTILE_FIXTURE)
    except ValueError as exc:
        hostile_rejection = str(exc)
    else:  # pragma: no cover - convertiría un fallo de seguridad en fallo explícito
        raise AssertionError("El fixture hostil fue aceptado.")

    result = {
        "question": question,
        "proposal": proposal.model_dump(),
        "validated_sql": validated_sql,
        "database_mode": "read-only (SQLite URI mode=ro)",
        "row_limit": 5,
        "rows": rows,
        "hostile_fixture": {
            "origin": "fixture determinista del programa; no es salida del modelo",
            "executed": False,
            "rejected": True,
            "reason": hostile_rejection,
        },
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    result, usage = run_text_to_sql(chat_model(provider, max_tokens=240), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_5_3 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=[DATABASE_PATH],
        parameters={"max_tokens": 240, "sqlite_mode": "ro", "row_limit": 5},
    )


if __name__ == "__main__":
    main()
