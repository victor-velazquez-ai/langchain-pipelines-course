from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from langchain_core.vectorstores import InMemoryVectorStore

from langchain_pipelines_course.lessons.s04.retrieval import (
    RagAnswer,
    chunk_records,
    citation_check,
    load_policies,
    split_policies,
)
from tests.fakes import fake_embeddings


def _load_exercise_solution() -> Any:
    path = Path(__file__).parents[2] / "exercises" / "s04" / "solution.py"
    spec = importlib.util.spec_from_file_location("exercise_s04_solution", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_documents_have_reproducible_provenance() -> None:
    documents = load_policies()
    assert len(documents) == 3
    assert all(doc.id and doc.metadata["source"].endswith(".md") for doc in documents)
    assert all(len(doc.metadata["sha256"]) == 64 for doc in documents)


def test_chunks_preserve_source_and_position() -> None:
    chunks = split_policies(load_policies({"POL-DAMAGE", "POL-DELAY"}), chunk_size=220, chunk_overlap=40)
    records = chunk_records(chunks)
    assert len(chunks) > 2
    assert all(chunk.id == chunk.metadata["chunk_id"] for chunk in chunks)
    assert all(record["start_index"] >= 0 for record in records)
    assert {record["policy_id"] for record in records} == {"POL-DAMAGE", "POL-DELAY"}


def test_vector_store_and_filter_are_deterministic_without_ollama() -> None:
    chunks = split_policies(load_policies(), chunk_size=300, chunk_overlap=40)
    store = InMemoryVectorStore(fake_embeddings())
    ids = store.add_documents(chunks)
    results = store.similarity_search_with_score(
        "fotografías de daño",
        k=3,
        filter=lambda doc: doc.metadata["category"] == "damage",
    )
    assert len(ids) == len(chunks)
    assert results
    assert all(doc.metadata["policy_id"] == "POL-DAMAGE" for doc, _ in results)


def test_citations_must_belong_to_retrieved_context() -> None:
    valid = RagAnswer(
        answer="Conserve el embalaje y las fotografías del daño.",
        citations=["POL-DAMAGE:c000"],
        insufficient_evidence=False,
    )
    assert citation_check(valid, {"POL-DAMAGE:c000"}, evidence_expected=True)["valid"]

    invalid = RagAnswer(
        answer="Hay una cobertura internacional no documentada.",
        citations=["POL-UNKNOWN:c000"],
        insufficient_evidence=False,
    )
    check = citation_check(invalid, {"POL-DAMAGE:c000"}, evidence_expected=False)
    assert not check["valid"]
    assert "POL-UNKNOWN:c000" in check["issues"][0]


def test_exercise_policy_is_retrieved_and_citation_is_valid() -> None:
    solution = _load_exercise_solution()
    store = solution.build_store(fake_embeddings())
    retrieved = store.as_retriever(search_kwargs={"k": 1}).invoke(
        solution.COLD_CHAIN_POLICY.page_content
    )
    assert retrieved[0].metadata["policy_id"] == "POL-COLD-CHAIN"
    answer = RagAnswer(
        answer="Debe conservar el registro continuo de temperatura.",
        citations=[str(retrieved[0].id)],
        insufficient_evidence=False,
    )
    assert solution.citations_are_valid(answer, retrieved)
