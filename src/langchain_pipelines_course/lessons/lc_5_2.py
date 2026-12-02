"""lc-5-2 · Extracción tipada por lotes con error visible por archivo."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.meridian import DATA_ROOT
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-5-2"
INVOICES_PATH = DATA_ROOT / "invoices"


class InvoiceRecord(BaseModel):
    """Fila reconciliada que acepta el pipeline de Meridian."""

    invoice_id: str = Field(pattern=r"^INV-\d{4}$")
    shipment_id: str = Field(pattern=r"^MEX-\d{4}$")
    customer: str
    currency: Literal["USD"]
    subtotal: Decimal = Field(gt=0)
    tax: Decimal = Field(ge=0)
    total: Decimal = Field(gt=0)
    status: Literal["open", "paid", "disputed", "draft"]
    issued_on: str

    @model_validator(mode="after")
    def reconcile_total(self) -> "InvoiceRecord":
        if self.subtotal + self.tax != self.total:
            raise ValueError("subtotal + tax debe coincidir exactamente con total")
        return self


def invoice_sources() -> list[tuple[Path, dict[str, Any]]]:
    return [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(INVOICES_PATH.glob("*.json"))
    ]


def partition_sources(
    sources: list[tuple[Path, dict[str, Any]]],
) -> tuple[list[tuple[Path, dict[str, Any]]], list[dict[str, str]]]:
    """No pide al modelo que invente campos que la fuente no contiene."""
    complete: list[tuple[Path, dict[str, Any]]] = []
    failures: list[dict[str, str]] = []
    for path, data in sources:
        missing = [name for name in ("tax", "total") if data.get(name) is None]
        if missing:
            failures.append(
                {
                    "file": path.name,
                    "stage": "source_validation",
                    "error": f"campos ausentes o nulos: {', '.join(missing)}",
                }
            )
        else:
            complete.append((path, data))
    return complete, failures


def run_extraction(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    sources = invoice_sources()
    complete, failures = partition_sources(sources)
    structured = model.with_structured_output(
        InvoiceRecord,
        method="json_schema",
        include_raw=True,
    )
    prompts = [
        "Convierte esta factura ficticia en InvoiceRecord. Conserva los valores; "
        f"no calcules ni inventes campos:\n{json.dumps(data, ensure_ascii=False)}"
        for _, data in complete
    ]

    started = time.perf_counter()
    outputs = structured.batch(
        prompts,
        config={"max_concurrency": 2},
        return_exceptions=True,
    )
    elapsed = time.perf_counter() - started
    ledger = UsageLedger(provider)
    rows: list[dict[str, Any]] = []

    for (path, _), output in zip(complete, outputs, strict=True):
        if isinstance(output, BaseException):
            failures.append({"file": path.name, "stage": "model", "error": str(output)})
            continue
        raw = output.get("raw")
        if raw is not None:
            ledger.record(f"extract:{path.name}", raw, elapsed / len(complete))
        parsed = output.get("parsed")
        error = output.get("parsing_error")
        if error is not None or not isinstance(parsed, InvoiceRecord):
            failures.append(
                {
                    "file": path.name,
                    "stage": "schema_validation",
                    "error": str(error or "el proveedor no devolvió InvoiceRecord"),
                }
            )
            continue
        row = parsed.model_dump(mode="json")
        row["source_file"] = path.name
        rows.append(row)

    reconciled_total = sum((Decimal(row["total"]) for row in rows), Decimal("0"))
    result = {
        "input_order": [path.name for path, _ in sources],
        "output_order": [row["source_file"] for row in rows],
        "typed_rows": rows,
        "failures": failures,
        "successful_documents": len(rows),
        "failed_documents": len(failures),
        "reconciled_total_usd": str(reconciled_total),
        "batch_preserves_input_index": True,
    }
    return result, ledger.as_dict(), [path for path, _ in sources]


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    result, usage, inputs = run_extraction(chat_model(provider, max_tokens=320), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_5_2 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=inputs,
        parameters={"max_tokens": 320, "max_concurrency": 2, "include_raw": True},
    )


if __name__ == "__main__":
    main()
