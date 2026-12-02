"""lc-2-4 · Retry acotado, fallback real y configuración separada."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.config import model_identity
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.models import chat_model

INPUT = {
    "shipment_id": "MEX-1842",
    "note": "Envío premium con 31 horas de retraso por inspección aduanal.",
}
RUN_CONFIG = {
    "run_name": "lc-2-4-resilient",
    "tags": ["lc-2-4", "retry", "fallback"],
    "metadata": {"client": "Meridian Logistics", "fictional_data": True},
    "max_concurrency": 1,
}


class TransientTransportError(ConnectionError):
    """Fallo inducido antes de llamar al proveedor primario."""


def run_resilient_demo(
    fallback_model: Any,
    requested_provider: str,
    fallback_provider: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempts = 0
    errors: list[dict[str, str]] = []
    fallback_started = 0.0
    ledger = UsageLedger(fallback_provider)

    def unavailable_transport(value: dict[str, str]) -> str:
        nonlocal attempts
        attempts += 1
        error = TransientTransportError(
            f"transporte primario no disponible; intento {attempts}"
        )
        errors.append({"type": type(error).__name__, "message": str(error)})
        raise error

    def mark_fallback(value: dict[str, str]) -> dict[str, str]:
        nonlocal fallback_started
        fallback_started = time.perf_counter()
        return value

    def record_fallback(message: Any) -> Any:
        ledger.record(
            "fallback_model",
            message,
            time.perf_counter() - fallback_started,
        )
        return message

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Resume la incidencia ficticia en una acción operativa y no prometas "
                "una fecha de liberación.",
            ),
            ("human", "{shipment_id}: {note}"),
        ]
    )
    primary = RunnableLambda(unavailable_transport).with_retry(
        retry_if_exception_type=(TransientTransportError,),
        wait_exponential_jitter=False,
        stop_after_attempt=2,
    )
    fallback = (
        RunnableLambda(mark_fallback)
        | prompt
        | fallback_model
        | RunnableLambda(record_fallback)
        | StrOutputParser()
    )
    resilient = primary.with_fallbacks(
        [fallback], exceptions_to_handle=(TransientTransportError,)
    ).with_config(RUN_CONFIG)
    started = time.perf_counter()
    output = resilient.invoke(INPUT)
    duration = time.perf_counter() - started
    return (
        {
            "input": INPUT,
            "requested_provider": requested_provider,
            "attempts": attempts,
            "stop_after_attempt": 2,
            "errors": errors,
            "provider_final": fallback_provider,
            "fallback_executed": True,
            "output": output,
            "config": RUN_CONFIG,
            "duration_seconds": duration,
            "note": "El fallo de transporte es determinista; la respuesta del fallback es real.",
        },
        {
            "requested_provider": requested_provider,
            "provider_final": fallback_provider,
            **ledger.as_dict(),
        },
    )


def main() -> None:
    parser = parser_for("lc-2-4")
    parser.add_argument(
        "--fallback-provider",
        choices=("anthropic", "openai", "ollama", "claude-sub"),
        default="openai",
    )
    args = parser.parse_args()
    provider = selected_provider(args)
    fallback_provider = args.fallback_provider
    result, usage = run_resilient_demo(
        chat_model(fallback_provider, max_tokens=120),
        provider,
        fallback_provider,
    )
    result["fallback_model"] = model_identity(fallback_provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_2_4 "
        f"--provider {provider} --fallback-provider {fallback_provider}"
        + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-2-4",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={
            "stop_after_attempt": 2,
            "fallback_provider": fallback_provider,
            "tags": RUN_CONFIG["tags"],
        },
    )


if __name__ == "__main__":
    main()
