"""lc-4-5 · RAG con citas verificables."""

from __future__ import annotations

import time

from langchain_core.vectorstores import InMemoryVectorStore

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.config import embedding_identity
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.lessons.s03.contracts import invoke_structured
from langchain_pipelines_course.lessons.s04.retrieval import (
    POLICY_DIR,
    RagAnswer,
    citation_check,
    load_policies,
    split_policies,
)
from langchain_pipelines_course.models import chat_model, embeddings_model

LESSON_ID = "lc-4-5"
QUESTIONS = (
    ("¿Qué evidencias debe conservar el cliente si recibió mercancía dañada?", True),
    ("¿Qué cobertura de seguro ofrece Meridian para envíos a Japón?", False),
)


def context_text(documents: list) -> str:
    return "\n\n".join(
        f"[{doc.id}]\n{doc.page_content}" for doc in documents
    )


def main() -> None:
    parser = parser_for(LESSON_ID)
    parser.add_argument(
        "--embed-provider", choices=("openai", "ollama"), default="openai"
    )
    args = parser.parse_args()
    provider = selected_provider(args)
    ledger = UsageLedger(provider)

    chunks = split_policies(load_policies())
    store = InMemoryVectorStore(embeddings_model(args.embed_provider))
    embedding_calls: list[dict[str, object]] = []
    started = time.perf_counter()
    store.add_documents(chunks)
    embedding_calls.append({"operation": "index", "seconds": time.perf_counter() - started})
    retriever = store.as_retriever(search_kwargs={"k": 3})

    model = chat_model(provider, max_tokens=600)
    structured = model.with_structured_output(RagAnswer, method="json_schema")
    cases = []
    for number, (question, evidence_expected) in enumerate(QUESTIONS, start=1):
        started = time.perf_counter()
        retrieved = retriever.invoke(question)
        embedding_calls.append(
            {"operation": f"retrieve_{number}", "seconds": time.perf_counter() - started}
        )
        prompt = f"""Eres el asistente interno de la empresa ficticia Meridian Logistics.
Responde solo con hechos explícitos del CONTEXTO. Cita exclusivamente los IDs
entre corchetes. Si el contexto no responde directamente la pregunta, indica
insufficient_evidence=true, citations=[] y explica que no hay evidencia.

PREGUNTA:
{question}

CONTEXTO:
{context_text(retrieved)}"""
        answer = invoke_structured(structured, prompt, ledger, f"generacion_{number}")
        retrieved_ids = {str(doc.id) for doc in retrieved}
        validation = citation_check(
            answer,
            retrieved_ids,
            evidence_expected=evidence_expected,
        )
        cases.append(
            {
                "question": question,
                "evidence_expected": evidence_expected,
                "retrieved": [
                    {
                        "chunk_id": doc.id,
                        "policy_id": doc.metadata["policy_id"],
                        "source": doc.metadata["source"],
                    }
                    for doc in retrieved
                ],
                "answer": answer.model_dump(mode="json"),
                "citation_validation": validation,
            }
        )

    embed_identity = embedding_identity(args.embed_provider)
    result = {
        "retrieval_provider": args.embed_provider,
        "embedding_model": embed_identity["model"],
        "embedding_digest": embed_identity.get("digest"),
        "generation_provider": provider,
        "cases": cases,
        "all_citations_valid": all(case["citation_validation"]["valid"] for case in cases),
        "embedding_calls": embedding_calls,
    }
    usage = ledger.as_dict()
    usage["embedding_calls"] = embedding_calls
    usage["embedding_pricing_usd_per_million_input_tokens"] = (
        0.02 if args.embed_provider == "openai" else None
    )
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_4_5 "
        f"--provider {provider} --embed-provider {args.embed_provider}"
        + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=sorted(POLICY_DIR.glob("*.md")),
        parameters={
            "embedding_provider": args.embed_provider,
            "embedding_model": embed_identity["model"],
            "retriever_k": 3,
            "generation_max_tokens": 600,
        },
    )
    if not result["all_citations_valid"]:
        raise SystemExit("Una respuesta produjo citas inválidas o contradijo el fixture.")


if __name__ == "__main__":
    main()
