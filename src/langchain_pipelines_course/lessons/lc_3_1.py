"""lc-3-1 · Pydantic y salida nativa."""

from __future__ import annotations

from pathlib import Path

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.lessons.s03.contracts import (
    ShipmentException,
    invoke_structured,
)
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-3-1"
EMAIL_PATH = Path(__file__).with_name("s03") / "data" / "damage_email.txt"


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    email = EMAIL_PATH.read_text(encoding="utf-8")
    ledger = UsageLedger(provider)

    model = chat_model(provider, max_tokens=500)
    structured = model.with_structured_output(
        ShipmentException,
        method="json_schema",
    )
    prompt = f"""Los datos son ficticios. Extrae la excepción logística del correo.
Usa códigos en inglés para exception_type y priority. No inventes hechos.

CORREO:
{email}"""
    exception = invoke_structured(structured, prompt, ledger, "extraccion_nativa")

    result = {
        "json_schema": ShipmentException.model_json_schema(),
        "pydantic_model": type(exception).__name__,
        "exception": exception.model_dump(mode="json"),
        "python_types": {
            "shipment_id": type(exception.shipment_id).__name__,
            "reported_at": type(exception.reported_at).__name__,
            "affected_items": type(exception.affected_items).__name__,
            "requires_escalation": type(exception.requires_escalation).__name__,
        },
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_3_1 "
        f"--provider {provider} --capture"
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        ledger.as_dict(),
        capture=args.capture,
        command=command,
        input_files=[EMAIL_PATH],
        parameters={"method": "json_schema", "max_tokens": 500},
    )


if __name__ == "__main__":
    main()
