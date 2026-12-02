"""Solución de referencia del ejercicio S06."""

from __future__ import annotations

import json
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, ToolCallLimitMiddleware
from langchain_core.tools import tool

from langchain_pipelines_course.meridian import shipment_by_id


@tool
def get_eta(shipment_id: str) -> str:
    """Devuelve el ETA de un envío ficticio por su ID MEX-XXXX."""
    shipment = shipment_by_id(shipment_id)
    return json.dumps(
        {"shipment_id": shipment_id, "eta": shipment["eta"] if shipment else None}
    )


def build_protected_eta_agent(model: Any) -> Any:
    return create_agent(
        model=model,
        tools=[get_eta],
        middleware=[
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            ToolCallLimitMiddleware(run_limit=2, exit_behavior="end"),
        ],
    )
