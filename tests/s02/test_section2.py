from __future__ import annotations

from exercises.s02.solution import (
    PIPELINE_CONFIG,
    build_enrichment,
    build_resilient_delivery,
    build_router as build_exercise_router,
)
from langchain_pipelines_course.lessons.lc_2_1 import run_pipeline
from langchain_pipelines_course.lessons.lc_2_2 import run_parallel_demo
from langchain_pipelines_course.lessons.lc_2_3 import RouteDecision, build_router
from langchain_pipelines_course.lessons.lc_2_4 import RUN_CONFIG, run_resilient_demo
from tests.fakes import fake_chat


def test_pipe_exposes_each_data_shape() -> None:
    result, usage = run_pipeline(fake_chat("Hecho verificado. Acción propuesta."), "openai")
    assert [item["type"] for item in result["boundaries"]] == [
        "dict",
        "ChatPromptValue",
        "AIMessage",
        "str",
    ]
    assert result["final_output"] == "Hecho verificado. Acción propuesta."
    assert usage["call_count"] == 1


def test_parallel_and_assign_preserve_the_original_ticket() -> None:
    result, usage = run_parallel_demo(fake_chat("Escalar y actualizar al cliente."), "openai", lookup_delay=0)
    value = result["parallel"]["value"]
    assert value["original"]["ticket_id"] == "TCK-204"
    assert value["shipment"]["shipment_id"] == "MEX-1842"
    assert value["policy"]["policy_id"] == "POL-DELAY"
    assert "MEX-1842" in value["context"]
    assert usage["call_count"] == 1


def test_runnable_branch_has_three_named_routes_and_default() -> None:
    router = build_router()
    expected = {
        "delay": "delay",
        "damage": "damage",
        "billing": "billing",
        "unknown": "default",
    }
    for route, branch in expected.items():
        value = router.invoke(
            {
                "ticket": {"ticket_id": f"T-{route}"},
                "decision": RouteDecision(route=route, confidence=0.9, reason="fixture"),
            }
        )
        assert value["branch"] == branch


def test_retry_stops_after_two_attempts_and_uses_real_runnable_fallback() -> None:
    fallback = fake_chat("Actualizar al cliente sin prometer fecha.")
    result, usage = run_resilient_demo(fallback, "claude-sub", "openai")
    assert result["attempts"] == 2
    assert len(result["errors"]) == 2
    assert result["fallback_executed"] is True
    assert result["provider_final"] == "openai"
    assert RUN_CONFIG["tags"] == ["lc-2-4", "retry", "fallback"]
    assert fallback.call_count == usage["call_count"] == 1


def test_section_2_exercise_covers_four_branches_fallback_and_tags() -> None:
    enrichment = build_enrichment()
    router = build_exercise_router()
    expected = {
        "delay": "delay",
        "damage": "damage",
        "billing": "billing",
        "unknown": "default",
    }
    for route, branch in expected.items():
        enriched = enrichment.invoke({"shipment_id": "MEX-1842", "route": route})
        assert router.invoke(enriched)["executed_branch"] == branch

    delivery, state = build_resilient_delivery(lambda item: {**item, "provider": "fallback"})
    output = delivery.invoke({"route": "delay"})
    assert state.attempts == 2
    assert state.fallback_calls == 1
    assert output["provider"] == "fallback"
    assert PIPELINE_CONFIG["tags"] == ["section-2", "retry", "fallback"]
