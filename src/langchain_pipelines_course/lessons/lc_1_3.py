"""lc-1-3 · Invoke, stream y batch sobre incidencias independientes."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.models import chat_model

SYSTEM = SystemMessage(
    "Eres el clasificador de incidencias ficticias de Meridian. "
    "Responde en una línea con tipo y siguiente acción."
)
INCIDENTS = [
    "MEX-1842 acumula 31 horas de retraso y sigue en inspección aduanal.",
    "MEX-2017 tiene daño exterior reportado en el centro de distribución.",
    "INV-1003 presenta un cargo que el cliente no reconoce.",
]


def messages(text: str) -> list[Any]:
    return [SYSTEM, HumanMessage(text)]


def combine_chunks(chunks: list[AIMessageChunk]) -> AIMessageChunk:
    """Une chunks en orden sin reescribir su contenido."""
    if not chunks:
        raise ValueError("Se requiere al menos un chunk.")
    combined = chunks[0]
    for chunk in chunks[1:]:
        combined = combined + chunk
    return combined


def run_modes(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    ledger = UsageLedger(provider)

    invoked = invoke_timed(model, messages(INCIDENTS[0]), ledger, "invoke")

    stream_started = time.perf_counter()
    chunks: list[dict[str, Any]] = []
    streamed_chunks: list[AIMessageChunk] = []
    for index, chunk in enumerate(model.stream(messages(INCIDENTS[1]))):
        streamed_chunks.append(chunk)
        chunks.append({"index": index, "text": text_content(chunk)})
    stream_seconds = time.perf_counter() - stream_started
    if not streamed_chunks:
        raise RuntimeError("El modelo no produjo ningún chunk.")
    combined = combine_chunks(streamed_chunks)
    ledger.record("stream", combined, stream_seconds)

    batch_inputs = [messages(item) for item in INCIDENTS]
    batch_started = time.perf_counter()
    batch_responses = model.batch(batch_inputs, config={"max_concurrency": 2})
    batch_seconds = time.perf_counter() - batch_started
    per_item_seconds = batch_seconds / max(len(batch_responses), 1)
    for index, response in enumerate(batch_responses):
        ledger.record(f"batch_{index}", response, per_item_seconds)

    return (
        {
            "invoke": {
                "input": INCIDENTS[0],
                "response": text_content(invoked),
            },
            "stream": {
                "input": INCIDENTS[1],
                "chunks": chunks,
                "chunk_count": len(chunks),
                "response": text_content(combined),
                "duration_seconds": stream_seconds,
            },
            "batch": {
                "inputs": INCIDENTS,
                "max_concurrency": 2,
                "duration_seconds": batch_seconds,
                "ordered_responses": [
                    {"index": index, "response": text_content(response)}
                    for index, response in enumerate(batch_responses)
                ],
                "note": "batch paraleliza en el cliente; no es la Batch API del proveedor.",
            },
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-1-3")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_modes(chat_model(provider, max_tokens=120), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_1_3 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-1-3",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 120, "max_concurrency": 2},
    )


if __name__ == "__main__":
    main()
