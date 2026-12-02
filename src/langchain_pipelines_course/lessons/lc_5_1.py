"""lc-5-1 · Resumen map-reduce explícito y observable."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.meridian import DATA_ROOT
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-5-1"
INCIDENT_PATH = DATA_ROOT / "incident-long.md"
FACT_HEADING = re.compile(r"(?m)^## (F-\d{2}) · .+$")

MAP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Resume un fragmento de un incidente logístico ficticio. Conserva el "
            "ID F-XX, hechos, tiempos y límites; no agregues datos.",
        ),
        ("human", "Fragmento:\n{chunk}"),
    ]
)

REDUCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Integra resúmenes parciales de un incidente ficticio. Devuelve un resumen "
            "breve que cite literalmente cada ID F-XX presente. No inventes hechos.",
        ),
        ("human", "Resúmenes de mapa:\n{mapped_summaries}"),
    ]
)


def split_incident(text: str) -> list[dict[str, str]]:
    """Separa por hechos y conserva su identificador como dato explícito."""
    matches = list(FACT_HEADING.finditer(text))
    chunks: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunks.append({"fact_id": match.group(1), "text": text[match.start() : end].strip()})
    if not chunks:
        raise ValueError("El informe no contiene encabezados F-XX.")
    return chunks


def incident_chunks(text: str) -> list[str]:
    """Compatibilidad didáctica: devuelve solo el texto de las cuatro unidades."""
    return [item["text"] for item in split_incident(text)]


def run_map_reduce(model: Any, provider: str, incident_text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    chunks = split_incident(incident_text)
    map_inputs = [MAP_PROMPT.invoke({"chunk": chunk["text"]}) for chunk in chunks]

    started = time.perf_counter()
    map_messages = model.batch(map_inputs, config={"max_concurrency": 2})
    map_seconds = time.perf_counter() - started

    ledger = UsageLedger(provider)
    mapped: list[dict[str, str]] = []
    for chunk, message in zip(chunks, map_messages, strict=True):
        ledger.record(f"map:{chunk['fact_id']}", message, map_seconds / len(chunks))
        mapped.append({"fact_id": chunk["fact_id"], "summary": text_content(message)})

    reduce_input = "\n\n".join(
        f"{item['fact_id']}: {item['summary']}" for item in mapped
    )
    final_message = invoke_timed(
        model,
        REDUCE_PROMPT.invoke({"mapped_summaries": reduce_input}),
        ledger,
        "reduce",
    )
    final_summary = text_content(final_message)
    expected_ids = [chunk["fact_id"] for chunk in chunks]

    result = {
        "original_characters": len(incident_text),
        "chunk_count": len(chunks),
        "chunks": [
            {"fact_id": chunk["fact_id"], "characters": len(chunk["text"])}
            for chunk in chunks
        ],
        "map_concurrency": 2,
        "map_summaries": mapped,
        "reduce_input_characters": len(reduce_input),
        "reduce_received_original": False,
        "final_summary": final_summary,
        "expected_fact_ids": expected_ids,
        "fact_ids_preserved": [fact_id for fact_id in expected_ids if fact_id in final_summary],
        "character_retention_ratio": round(len(final_summary) / len(incident_text), 4),
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    incident_text = INCIDENT_PATH.read_text(encoding="utf-8")
    result, usage = run_map_reduce(chat_model(provider, max_tokens=320), provider, incident_text)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_5_1 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=[INCIDENT_PATH],
        parameters={"max_tokens": 320, "max_concurrency": 2, "run_budget_usd": 0.25},
    )


if __name__ == "__main__":
    main()
