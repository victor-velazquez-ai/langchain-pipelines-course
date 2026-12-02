"""lc-4-3 · Embeddings de OpenAI (con ruta local opcional)."""

from __future__ import annotations

import time

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.config import embedding_identity
from langchain_pipelines_course.lesson_utils import parser_for
from langchain_pipelines_course.lessons.s04.retrieval import (
    POLICY_DIR,
    cosine_similarity,
    load_policies,
)
from langchain_pipelines_course.models import embeddings_model

LESSON_ID = "lc-4-3"
QUERIES = (
    "¿Qué fotografías debe conservar el cliente si la mercancía llegó dañada?",
    "¿Cuándo se escala un retraso premium en aduana?",
    "¿Cómo se registra una disputa de facturación?",
)


def main() -> None:
    parser = parser_for(LESSON_ID)
    args = parser.parse_args()
    provider = args.provider or "openai"
    if provider not in {"openai", "ollama"}:
        parser.error("lc-4-3 admite embeddings de OpenAI u Ollama opcional")

    documents = load_policies()
    embeddings = embeddings_model(provider)
    calls: list[dict[str, object]] = []
    started = time.perf_counter()
    document_vectors = embeddings.embed_documents([doc.page_content for doc in documents])
    calls.append({"operation": "embed_documents", "seconds": time.perf_counter() - started})

    query_vectors = []
    for index, query in enumerate(QUERIES):
        started = time.perf_counter()
        query_vectors.append(embeddings.embed_query(query))
        calls.append(
            {"operation": f"embed_query_{index + 1}", "seconds": time.perf_counter() - started}
        )

    similarities = []
    for query, query_vector in zip(QUERIES, query_vectors, strict=True):
        scores = [
            {
                "policy_id": document.metadata["policy_id"],
                "cosine_similarity": round(cosine_similarity(query_vector, vector), 6),
            }
            for document, vector in zip(documents, document_vectors, strict=True)
        ]
        similarities.append({"query": query, "scores": sorted(scores, key=lambda x: -x["cosine_similarity"])})

    identity = embedding_identity(provider)
    result = {
        "embedding_provider": provider,
        "embedding_model": identity["model"],
        "embedding_digest": identity.get("digest"),
        "dimension": len(document_vectors[0]),
        "first_document_values": [round(value, 6) for value in document_vectors[0][:8]],
        "first_query_values": [round(value, 6) for value in query_vectors[0][:8]],
        "similarities": similarities,
        "api_cost_note": "El precio se calcula por tokens de entrada; ver INDEX.",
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
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_4_3 "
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
        parameters={"embedding_model": identity["model"]},
        model_identity_override=identity,
    )


if __name__ == "__main__":
    main()
