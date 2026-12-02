"""Solución: valida y permite como máximo una reparación."""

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
    try:
        return BusinessShipmentException.model_validate(draft.model_dump())
    except ValidationError as error:
        repaired = repair(error)
        return BusinessShipmentException.model_validate(repaired)
