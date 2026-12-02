"""Solución actual del ejercicio S07."""

from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


def migrated_request(shipment_id: str) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [("human", "Consulta el estado confirmado de {shipment_id}.")]
    )
    pipeline = prompt | RunnableLambda(
        lambda value: {
            "shipment_id": shipment_id,
            "message": value.to_messages()[0].content,
            "operation": "invoke",
        }
    )
    return pipeline.invoke({"shipment_id": shipment_id})
