"""lc-2-3 · El modelo clasifica; RunnableBranch controla el programa."""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.models import chat_model


class RouteDecision(BaseModel):
    route: Literal["delay", "damage", "billing", "unknown"]
    confidence: float = Field(ge=0, le=1)
    reason: str


TICKETS = [
    {"ticket_id": "TCK-301", "text": "MEX-1842 lleva 31 horas retrasado."},
    {"ticket_id": "TCK-302", "text": "MEX-2017 tiene la caja rota y piezas golpeadas."},
    {"ticket_id": "TCK-303", "text": "INV-1003 contiene un cargo duplicado."},
    {"ticket_id": "TCK-304", "text": "Quiero cambiar la contraseña del portal."},
]


def build_router() -> RunnableBranch:
    def handled(branch: str, action: str):
        return RunnableLambda(
            lambda item: {
                "ticket_id": item["ticket"]["ticket_id"],
                "text": item["ticket"].get("text"),
                "decision": item["decision"].model_dump(),
                "branch": branch,
                "action": action,
            }
        )

    return RunnableBranch(
        (
            lambda item: item["decision"].route == "delay",
            handled("delay", "consultar POL-DELAY y confirmar el último evento"),
        ),
        (
            lambda item: item["decision"].route == "damage",
            handled("damage", "abrir expediente y solicitar evidencia fotográfica"),
        ),
        (
            lambda item: item["decision"].route == "billing",
            handled("billing", "vincular factura y revisar el concepto cuestionado"),
        ),
        handled("default", "derivar a soporte general sin inventar una política"),
    )


def route_branch() -> RunnableBranch:
    """Versión compacta para inspeccionar sólo la cola elegida."""
    return RunnableBranch(
        (lambda item: item["decision"].route == "delay", RunnableLambda(lambda _: "cola-operaciones")),
        (lambda item: item["decision"].route == "damage", RunnableLambda(lambda _: "cola-reclamaciones")),
        (lambda item: item["decision"].route == "billing", RunnableLambda(lambda _: "cola-facturacion")),
        RunnableLambda(lambda _: "revision-manual"),
    )


def run_routing_demo(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Clasifica tickets ficticios de Meridian. Usa unknown para solicitudes "
                "fuera de retrasos, daños o facturación.",
            ),
            ("human", "{text}"),
        ]
    )
    options: dict[str, Any] = {"include_raw": True}
    if provider == "anthropic":
        options["method"] = "json_schema"
    structured = model.with_structured_output(RouteDecision, **options)
    ledger = UsageLedger(provider)
    router = build_router()

    def classify(ticket: dict[str, str]) -> dict[str, Any]:
        started = time.perf_counter()
        value = structured.invoke(prompt.invoke(ticket))
        raw = value["raw"]
        ledger.record(ticket["ticket_id"], raw, time.perf_counter() - started)
        if value["parsing_error"] or value["parsed"] is None:
            raise RuntimeError(
                f"No se pudo clasificar {ticket['ticket_id']}: {value['parsing_error']}"
            )
        return {"ticket": ticket, "decision": value["parsed"]}

    pipeline = RunnableLambda(classify) | router
    rows: list[dict[str, Any]] = []
    for ticket in TICKETS:
        routed = pipeline.invoke(ticket)
        rows.append(
            {
                "ticket_id": routed["ticket_id"],
                "text": routed["text"],
                "decision": routed["decision"],
                "executed_branch": routed["branch"],
                "output": routed,
            }
        )
    return {"tickets": rows}, ledger.as_dict()


def main() -> None:
    parser = parser_for("lc-2-3")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_routing_demo(chat_model(provider, max_tokens=180), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_2_3 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-2-3",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 180, "routes": 4, "structured": True},
    )


if __name__ == "__main__":
    main()
