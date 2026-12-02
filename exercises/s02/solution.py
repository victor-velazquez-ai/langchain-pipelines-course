"""Solución de referencia · sección 2."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

PIPELINE_CONFIG = {
    "run_name": "s02-exercise",
    "tags": ["section-2", "retry", "fallback"],
    "metadata": {"fictional_data": True},
}


def build_enrichment():
    parallel = RunnableParallel(
        original=RunnablePassthrough(),
        shipment=RunnableLambda(
            lambda ticket: {"shipment_id": ticket["shipment_id"], "found": True}
        ),
        policy=RunnableLambda(
            lambda ticket: {"policy_id": f"POL-{ticket['route'].upper()}"}
        ),
    )
    return parallel | RunnablePassthrough.assign(
        context=RunnableLambda(
            lambda item: (
                f"{item['shipment']['shipment_id']}|{item['policy']['policy_id']}"
            )
        )
    )


def build_router() -> RunnableBranch:
    def branch(name: str):
        return RunnableLambda(lambda item: {**item, "executed_branch": name})

    return RunnableBranch(
        (lambda item: item["original"]["route"] == "delay", branch("delay")),
        (lambda item: item["original"]["route"] == "damage", branch("damage")),
        (lambda item: item["original"]["route"] == "billing", branch("billing")),
        branch("default"),
    )


class TransientDeliveryError(ConnectionError):
    pass


class DeliveryState:
    def __init__(self) -> None:
        self.attempts = 0
        self.fallback_calls = 0
        self.errors: list[str] = []


def build_resilient_delivery(
    fallback: Callable[[dict[str, Any]], Any],
) -> tuple[Any, DeliveryState]:
    state = DeliveryState()

    def primary(value: dict[str, Any]) -> Any:
        state.attempts += 1
        error = TransientDeliveryError(f"fallo transitorio {state.attempts}")
        state.errors.append(str(error))
        raise error

    def counted_fallback(value: dict[str, Any]) -> Any:
        state.fallback_calls += 1
        return fallback(value)

    runnable = RunnableLambda(primary).with_retry(
        retry_if_exception_type=(TransientDeliveryError,),
        wait_exponential_jitter=False,
        stop_after_attempt=2,
    ).with_fallbacks(
        [RunnableLambda(counted_fallback)],
        exceptions_to_handle=(TransientDeliveryError,),
    ).with_config(PIPELINE_CONFIG)
    return runnable, state


def retry_then_fallback(
    primary: Callable[[], Any],
    fallback: Callable[[], Any],
) -> tuple[Any, int, bool]:
    attempts = 0
    for _ in range(2):
        attempts += 1
        try:
            return primary(), attempts, False
        except ConnectionError:
            pass
    return fallback(), attempts, True


def route_category(category: str) -> str:
    return {
        "delay": "cola-operaciones",
        "damage": "cola-reclamaciones",
        "billing": "cola-facturacion",
    }.get(category, "revision-manual")
