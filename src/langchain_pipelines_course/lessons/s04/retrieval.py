"""Carga, chunking y validación de citas para la sección 4."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from ...meridian import DATA_ROOT, REPO_ROOT

POLICY_DIR = DATA_ROOT / "policies"


def load_policy(path: Path) -> Document:
    """Convierte un Markdown corto en Document sin un loader adicional."""

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    prefix = "<!-- metadata: "
    if not lines or not lines[0].startswith(prefix) or not lines[0].endswith(" -->"):
        raise ValueError(f"Falta metadata válida en {path.name}")
    metadata = json.loads(lines[0].removeprefix(prefix).removesuffix(" -->"))
    content = "\n".join(lines[2:]).strip()
    metadata.update(
        {
            "source": path.relative_to(REPO_ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "character_count": len(content),
        }
    )
    return Document(
        id=f"{metadata['policy_id']}:{metadata['revision']}",
        page_content=content,
        metadata=metadata,
    )


def load_policies(policy_ids: set[str] | None = None) -> list[Document]:
    documents = [load_policy(path) for path in sorted(POLICY_DIR.glob("*.md"))]
    if policy_ids is None:
        return documents
    return [doc for doc in documents if doc.metadata["policy_id"] in policy_ids]


def split_policies(
    documents: list[Document],
    *,
    chunk_size: int = 360,
    chunk_overlap: int = 60,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        keep_separator=True,
    )
    raw_chunks = splitter.split_documents(documents)
    counters: dict[str, int] = {}
    chunks: list[Document] = []
    for raw in raw_chunks:
        policy_id = raw.metadata["policy_id"]
        number = counters.get(policy_id, 0)
        counters[policy_id] = number + 1
        metadata = {
            **raw.metadata,
            "chunk_number": number,
            "chunk_size_setting": chunk_size,
            "chunk_overlap_setting": chunk_overlap,
        }
        chunk_id = f"{policy_id}:c{number:03d}"
        metadata["chunk_id"] = chunk_id
        chunks.append(Document(id=chunk_id, page_content=raw.page_content, metadata=metadata))
    return chunks


def visible_overlap(left: str, right: str) -> int:
    """Mide el solapamiento literal que realmente quedó entre dos chunks."""

    maximum = min(len(left), len(right))
    for size in range(maximum, 0, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def chunk_records(chunks: list[Document]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    previous_by_policy: dict[str, Document] = {}
    for chunk in chunks:
        policy_id = chunk.metadata["policy_id"]
        previous = previous_by_policy.get(policy_id)
        start = int(chunk.metadata.get("start_index", -1))
        records.append(
            {
                "chunk_id": chunk.id,
                "policy_id": policy_id,
                "source": chunk.metadata["source"],
                "chunk_number": chunk.metadata["chunk_number"],
                "start_index": start,
                "end_index": start + len(chunk.page_content) if start >= 0 else None,
                "character_count": len(chunk.page_content),
                "visible_overlap_with_previous": (
                    visible_overlap(previous.page_content, chunk.page_content) if previous else 0
                ),
                "text": chunk.page_content,
            }
        )
        previous_by_policy[policy_id] = chunk
    return records


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Los vectores deben tener la misma dimensión.")
    denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(
        sum(x * x for x in right)
    )
    if denominator == 0:
        return 0.0
    return sum(x * y for x, y in zip(left, right, strict=True)) / denominator


class RagAnswer(BaseModel):
    answer: str = Field(min_length=10, max_length=700)
    citations: list[str] = Field(default_factory=list)
    insufficient_evidence: bool


def citation_check(
    answer: RagAnswer,
    retrieved_ids: set[str],
    *,
    evidence_expected: bool | None = None,
) -> dict[str, Any]:
    cited = set(answer.citations)
    issues: list[str] = []
    unknown = sorted(cited - retrieved_ids)
    if unknown:
        issues.append(f"citas no recuperadas: {unknown}")
    if answer.insufficient_evidence and cited:
        issues.append("una respuesta sin evidencia no debe incluir citas")
    if not answer.insufficient_evidence and not cited:
        issues.append("una respuesta afirmativa necesita al menos una cita")
    if evidence_expected is True and answer.insufficient_evidence:
        issues.append("el fixture contestable fue marcado sin evidencia")
    if evidence_expected is False and not answer.insufficient_evidence:
        issues.append("el fixture fuera de corpus fue contestado como si hubiera evidencia")
    return {
        "valid": not issues,
        "retrieved_ids": sorted(retrieved_ids),
        "cited_ids": sorted(cited),
        "issues": issues,
    }
