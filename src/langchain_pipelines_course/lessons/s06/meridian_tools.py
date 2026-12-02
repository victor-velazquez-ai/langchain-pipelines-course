"""Tools locales y serialización visible para las lecciones de la sección 6."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool

from langchain_pipelines_course.lesson_utils import text_content
from langchain_pipelines_course.meridian import (
    load_invoices,
    load_policy_documents,
    shipment_by_id,
)


@tool
def get_shipment_status(shipment_id: str) -> str:
    """Devuelve el estado operativo de un envío ficticio por su ID MEX-XXXX."""
    shipment = shipment_by_id(shipment_id)
    payload = shipment or {"error": f"Envío no encontrado: {shipment_id}"}
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_policy(policy_id: str) -> str:
    """Devuelve una política ficticia por su ID, por ejemplo POL-DELAY."""
    document = next(
        (
            item
            for item in load_policy_documents()
            if item.metadata["policy_id"] == policy_id
        ),
        None,
    )
    payload = (
        {
            "policy_id": document.metadata["policy_id"],
            "revision": document.metadata["revision"],
            "content": document.page_content,
        }
        if document
        else {"error": f"Política no encontrada: {policy_id}"}
    )
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_invoice(invoice_id: str) -> str:
    """Devuelve una factura ficticia por su ID INV-XXXX."""
    invoice = next(
        (item for item in load_invoices() if item["invoice_id"] == invoice_id),
        None,
    )
    payload = invoice or {"error": f"Factura no encontrada: {invoice_id}"}
    return json.dumps(payload, ensure_ascii=False)


def message_record(message: BaseMessage) -> dict[str, Any]:
    record: dict[str, Any] = {
        "type": message.type,
        "content": text_content(message),
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        record["tool_calls"] = tool_calls
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        record["tool_call_id"] = tool_call_id
    status = getattr(message, "status", None)
    if status:
        record["status"] = status
    return record
