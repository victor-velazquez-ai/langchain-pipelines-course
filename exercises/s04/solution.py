"""Solución: agrega una política y valida sus citas."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from langchain_pipelines_course.lessons.s04.retrieval import RagAnswer

COLD_CHAIN_POLICY = Document(
    id="POL-COLD-CHAIN:c000",
    page_content=(
        "Los envíos refrigerados deben conservar un registro continuo de "
        "temperatura y fotografiar el indicador al recibir la carga."
    ),
    metadata={"policy_id": "POL-COLD-CHAIN", "category": "cold-chain"},
)


def build_store(embeddings: Embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embeddings)
    store.add_documents([COLD_CHAIN_POLICY])
    return store


def citations_are_valid(answer: RagAnswer, retrieved: list[Document]) -> bool:
    retrieved_ids = {str(document.id) for document in retrieved}
    return set(answer.citations).issubset(retrieved_ids)
