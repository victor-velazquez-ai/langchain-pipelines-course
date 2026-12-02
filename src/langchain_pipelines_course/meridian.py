"""Acceso a los datos ficticios de Meridian Logistics."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "meridian"


def load_shipments() -> list[dict[str, Any]]:
    return json.loads((DATA_ROOT / "shipments.json").read_text(encoding="utf-8"))


def shipment_by_id(shipment_id: str) -> dict[str, Any] | None:
    return next((row for row in load_shipments() if row["shipment_id"] == shipment_id), None)


def load_invoices() -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((DATA_ROOT / "invoices").glob("*.json"))
    ]


def load_policy_documents() -> list[Document]:
    documents: list[Document] = []
    for path in sorted((DATA_ROOT / "policies").glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        metadata = json.loads(lines[0].removeprefix("<!-- metadata: ").removesuffix(" -->"))
        metadata["source"] = path.relative_to(REPO_ROOT).as_posix()
        documents.append(
            Document(
                id=f"{metadata['policy_id']}:{metadata['revision']}",
                page_content="\n".join(lines[2:]).strip(),
                metadata=metadata,
            )
        )
    return documents


PROHIBITED_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def validate_select(sql: str) -> str:
    candidate = sql.strip().removesuffix(";").strip()
    if not re.match(r"^SELECT\b", candidate, re.IGNORECASE):
        raise ValueError("Solo se permite una sentencia SELECT.")
    if ";" in candidate or PROHIBITED_SQL.search(candidate):
        raise ValueError("La consulta contiene más de una sentencia o una operación no permitida.")
    return candidate


def execute_readonly(sql: str, *, row_limit: int = 10) -> list[dict[str, Any]]:
    candidate = validate_select(sql)
    limited = f"SELECT * FROM ({candidate}) AS consulta LIMIT ?"
    database_uri = f"file:{(DATA_ROOT / 'meridian.db').as_posix()}?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(limited, (row_limit,)).fetchall()
    return [dict(row) for row in rows]
