"""Solución de referencia del ejercicio de sección 5."""

from langchain_pipelines_course.meridian import validate_select


def reconcile_complete(invoices: list[dict]) -> float:
    return round(sum(item["total"] for item in invoices if item.get("total") is not None), 2)


def validate_read_query(sql: str) -> str:
    return validate_select(sql)


def bounded_history(messages: list[dict], limit: int = 6) -> list[dict]:
    if limit < 1:
        raise ValueError("limit debe ser positivo")
    return messages[-limit:]
