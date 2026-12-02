"""lc-4-4 · Vector store y retriever."""

from __future__ import annotations

import time

from langchain_core.vectorstores import InMemoryVectorStore

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.config import embedding_identity
from langchain_pipelines_course.lesson_utils import parser_for
from langchain_pipelines_course.lessons.s04.retrieval import (
    POLICY_DIR,
    load_policies,
    split_policies,
)
from langchain_pipelines_course.models import embeddings_model

LESSON_ID = "lc-4-4"
QUERY = "¿Qué evidencia se necesita para reclamar mercancía dañada?"


def main() -> None:
    parser = parser_for(LESSON_ID)
    args = parser.parse_args()
    provider = args.provider or "openai"
    if provider not in {"openai", "ollama"}:
        parser.error("lc-4-4 admite embeddings de OpenAI u Ollama opcional")

    chunks = split_policies(load_policies())
    store = InMemoryVectorStore(embeddings_model(provider))
    calls: list[dict[str, object]] = []

    started = time.perf_counter()
    indexed_ids = store.add_documents(chunks)
    calls.append({"operation": "add_documents", "seconds": time.perf_counter() - started})

    started = time.perf_counter()
    scored = store.similarity_search_with_score(QUERY, k=4)
    calls.append({"operation": "similarity_search_with_score", "seconds": time.perf_counter() - started})

    started = time.perf_counter()
    damage_only = store.similarity_search_with_score(
        QUERY,
        k=4,
        filter=lambda doc: doc.metadata["category"] == "damage",
    )
    calls.append({"operation": "filtered_search", "seconds": time.perf_counter() - started})

    retriever = store.as_retriever(search_kwargs={"k": 3})
    started = time.perf_counter()
    top_three = retriever.invoke(QUERY)
    calls.append({"operation": "retriever.invoke", "seconds": time.perf_counter() - started})

    identity = embedding_identity(provider)
    result = {
        "embedding_provider": provider,
        "embedding_model": identity["model"],
        "embedding_digest": identity.get("digest"),
        "indexed_ids": indexed_ids,
        "query": QUERY,
        "scored_top_k": [
            {"chunk_id": doc.id, "policy_id": doc.metadata["policy_id"], "score": round(score, 6)}
            for doc, score in scored
        ],
        "filter": {"category": "damage"},
        "filtered_top_k": [
            {"chunk_id": doc.id, "policy_id": doc.metadata["policy_id"], "score": round(score, 6)}
            for doc, score in damage_only
        ],
        "retriever_k": 3,
        "retriever_ids": [doc.id for doc in top_three],
        "store_scope": "in-memory; desaparece al terminar el proceso",
    }
    usage = {
        "provider": provider,
        "model": identity["model"],
        "call_count": len(calls),
        "calls": calls,
        "token_counts_available": False,
        "pricing_usd_per_million_input_tokens": 0.02 if provider == "openai" else None,
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_4_4 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=sorted(POLICY_DIR.glob("*.md")),
        parameters={"embedding_model": identity["model"], "k": 3},
        model_identity_override=identity,
    )


if __name__ == "__main__":
    main()
