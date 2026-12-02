"""Starter: agrega una política y valida sus citas."""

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
    raise NotImplementedError("Indexa la política nueva")


def citations_are_valid(answer: RagAnswer, retrieved: list[Document]) -> bool:
    raise NotImplementedError("Comprueba pertenencia al conjunto recuperado")
