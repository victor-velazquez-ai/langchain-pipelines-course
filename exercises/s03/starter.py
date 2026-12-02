"""Starter: valida y permite como máximo una reparación."""

from collections.abc import Callable

from langchain_pipelines_course.lessons.s03.contracts import (
    BusinessShipmentException,
    DamageExceptionDraft,
)
from pydantic import ValidationError


def validate_or_repair_once(
    draft: DamageExceptionDraft,
    repair: Callable[[ValidationError], BusinessShipmentException],
) -> BusinessShipmentException:
    """Devuelve el objeto válido o llama ``repair`` exactamente una vez."""

    raise NotImplementedError("Implementa la validación y una sola reparación")
