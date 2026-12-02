"""lc-1-1 · La misma incidencia con una interfaz y dos proveedores."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.config import model_identity
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.models import unified_chat_model

INCIDENT = (
    "Incidencia MEX-1842: envío premium con 31 horas de retraso. "
    "Último evento: inspección aduanal secundaria."
)
SYSTEM = (
    "Eres analista de operaciones de Meridian Logistics. La empresa y sus datos "
    "son ficticios. Resume el riesgo y propone una sola acción verificable."
)


def run_provider(
    provider: str,
    *,
    model: Any | None = None,
    identity: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ejecuta el contrato común; ``model`` permite pruebas sin red."""
    active_model = model or unified_chat_model(provider, max_tokens=160)
    ledger = UsageLedger(provider)
    response = invoke_timed(
        active_model,
        [SystemMessage(SYSTEM), HumanMessage(INCIDENT)],
        ledger,
        "MEX-1842",
    )
    resolved_identity = identity or model_identity(provider)
    return (
        {
            "provider": provider,
            "model": resolved_identity,
            "incident_id": "MEX-1842",
            "response": text_content(response),
            "latency_seconds": ledger.calls[0].latency_seconds,
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-1-1")
    parser.add_argument(
        "--also-provider",
        choices=("anthropic", "openai", "ollama", "claude-sub"),
        help="Segundo proveedor para comparar la misma entrada.",
    )
    args = parser.parse_args()
    provider = selected_provider(args)
    providers = [provider]
    if args.also_provider and args.also_provider != provider:
        providers.append(args.also_provider)

    runs: list[dict[str, Any]] = []
    usage_by_provider: dict[str, Any] = {}
    for current in providers:
        result, usage = run_provider(current)
        runs.append(result)
        usage_by_provider[current] = usage

    usage = {
        "provider": provider,
        "by_provider": usage_by_provider,
        "call_count": sum(item["call_count"] for item in usage_by_provider.values()),
        "metrics_narratable_as_api": provider != "claude-sub",
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_1_1 "
        f"--provider {provider}"
    )
    if args.also_provider:
        command += f" --also-provider {args.also_provider}"
    if args.capture:
        command += " --capture"
    publish_result(
        "lc-1-1",
        provider,
        {"input": INCIDENT, "runs": runs},
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 160, "providers": providers},
    )


if __name__ == "__main__":
    main()
