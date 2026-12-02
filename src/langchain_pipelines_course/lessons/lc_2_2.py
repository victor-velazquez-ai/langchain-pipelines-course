"""lc-2-2 · Consultas independientes en paralelo y contexto conservado."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.meridian import (
    DATA_ROOT,
    load_policy_documents,
    shipment_by_id,
)
from langchain_pipelines_course.models import chat_model

TICKET = {
    "ticket_id": "TCK-204",
    "shipment_id": "MEX-1842",
    "category": "delay",
    "question": "¿Qué debe hacer operaciones ahora?",
}


def _find_shipment(ticket: dict[str, str], lookup_delay: float) -> dict[str, Any]:
    time.sleep(lookup_delay)
    shipment = shipment_by_id(ticket["shipment_id"])
    if shipment is None:
        raise LookupError(f"Envío no encontrado: {ticket['shipment_id']}")
    return shipment


def _find_policy(ticket: dict[str, str], lookup_delay: float) -> dict[str, Any]:
    time.sleep(lookup_delay)
    category = ticket.get("category", "delay")
    document = next(
        item
        for item in load_policy_documents()
        if item.metadata["category"] == category
    )
    return {
        "policy_id": document.metadata["policy_id"],
        "revision": document.metadata["revision"],
        "excerpt": document.page_content[:420],
    }


def build_parallel(*, lookup_delay: float = 0.0):
    """Construye las ramas independientes y conserva la entrada original."""
    def find_shipment(ticket: dict[str, str]) -> dict[str, Any]:
        return _find_shipment(ticket, lookup_delay)

    def find_policy(ticket: dict[str, str]) -> dict[str, Any]:
        return _find_policy(ticket, lookup_delay)

    parallel = RunnableParallel(
        original=RunnablePassthrough(),
        shipment=RunnableLambda(find_shipment),
        policy=RunnableLambda(find_policy),
    )

    def common_context(value: dict[str, Any]) -> str:
        shipment = value["shipment"]
        policy = value["policy"]
        return (
            f"{shipment['shipment_id']} | estado={shipment['status']} | "
            f"retraso_horas={shipment['delay_hours']} | servicio={shipment['service_level']} | "
            f"política={policy['policy_id']} revisión={policy['revision']} | "
            f"directriz={policy['excerpt']}"
        )

    return parallel | RunnablePassthrough.assign(
        context=RunnableLambda(common_context)
    )


def run_parallel_demo(
    model: Any,
    provider: str,
    *,
    lookup_delay: float = 0.18,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sequential_started = time.perf_counter()
    # La línea base ejecuta las mismas dos búsquedas una después de otra.
    sequential = {
        "shipment": _find_shipment(TICKET, lookup_delay),
        "policy": _find_policy(TICKET, lookup_delay),
    }
    sequential_seconds = time.perf_counter() - sequential_started
    enriched_pipeline = build_parallel(lookup_delay=lookup_delay)
    parallel_started = time.perf_counter()
    enriched = enriched_pipeline.invoke(TICKET)
    parallel_seconds = time.perf_counter() - parallel_started

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Propón una acción breve usando sólo el contexto ficticio dado. "
                "La revisión identifica la versión del documento; no es una caducidad.",
            ),
            ("human", "{context}\nPregunta: {question}"),
        ]
    )
    ledger = UsageLedger(provider)
    model_started = time.perf_counter()

    def record_message(message: Any) -> Any:
        ledger.record("contexto_comun", message, time.perf_counter() - model_started)
        return message

    answer_chain = prompt | model | RunnableLambda(record_message) | StrOutputParser()
    answer = answer_chain.invoke(
        {"context": enriched["context"], "question": TICKET["question"]}
    )
    return (
        {
            "sequential": {"duration_seconds": sequential_seconds, "value": sequential},
            "parallel": {"duration_seconds": parallel_seconds, "value": enriched},
            "speedup_ratio": (
                sequential_seconds / parallel_seconds if parallel_seconds else None
            ),
            "model_answer": answer,
            "timing_note": "Medición de esta máquina; no es un benchmark universal.",
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-2-2")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_parallel_demo(chat_model(provider, max_tokens=120), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_2_2 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-2-2",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=[
            DATA_ROOT / "shipments.json",
            DATA_ROOT / "policies" / "POL-DELAY.md",
        ],
        parameters={"max_tokens": 120, "simulated_lookup_delay_seconds": 0.18},
    )


if __name__ == "__main__":
    main()
