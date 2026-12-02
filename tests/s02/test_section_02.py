from __future__ import annotations

import importlib.util
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser

from langchain_pipelines_course.lessons.lc_2_1 import build_prompt
from langchain_pipelines_course.lessons.lc_2_2 import build_parallel
from langchain_pipelines_course.lessons.lc_2_3 import RouteDecision, route_branch
from tests.fakes import fake_chat


ROOT = Path(__file__).resolve().parents[2]


def load_solution():
    path = ROOT / "exercises" / "s02" / "solution.py"
    spec = importlib.util.spec_from_file_location("exercise_s02_solution", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lcel_pipe_preserves_expected_shape() -> None:
    pipeline = build_prompt() | fake_chat("resumen") | StrOutputParser()
    assert pipeline.invoke({"note": "MEX-1842 retrasado"}) == "resumen"


def test_parallel_keeps_original_and_adds_context() -> None:
    result = build_parallel().invoke({"shipment_id": "MEX-1842"})
    assert result["original"] == {"shipment_id": "MEX-1842"}
    assert result["shipment"]["shipment_id"] == "MEX-1842"
    assert result["policy"]["policy_id"] == "POL-DELAY"
    assert "MEX-1842" in result["context"]


def test_every_route_has_visible_branch() -> None:
    expected = {
        "delay": "cola-operaciones",
        "damage": "cola-reclamaciones",
        "billing": "cola-facturacion",
        "unknown": "revision-manual",
    }
    for route, branch in expected.items():
        decision = RouteDecision(route=route, confidence=0.9, reason="fixture")
        assert route_branch().invoke({"decision": decision}) == branch


def test_exercise_retry_is_bounded_and_falls_back() -> None:
    solution = load_solution()
    calls = {"primary": 0, "fallback": 0}

    def primary():
        calls["primary"] += 1
        raise ConnectionError("transitorio")

    def fallback():
        calls["fallback"] += 1
        return "local-real"

    result, attempts, used_fallback = solution.retry_then_fallback(primary, fallback)
    assert (result, attempts, used_fallback) == ("local-real", 2, True)
    assert calls == {"primary": 2, "fallback": 1}


def test_exercise_routes_default_explicitly() -> None:
    solution = load_solution()
    assert solution.route_category("delay") == "cola-operaciones"
    assert solution.route_category("other") == "revision-manual"
