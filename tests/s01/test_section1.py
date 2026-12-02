from __future__ import annotations

from langchain_core.messages import AIMessage

from exercises.s01.solution import cache_probe, classify_batch
from langchain_pipelines_course.lessons.lc_1_1 import run_provider
from langchain_pipelines_course.lessons.lc_1_2 import build_prompts, run_demo
from langchain_pipelines_course.lessons.lc_1_3 import run_modes
from langchain_pipelines_course.lessons.lc_1_4 import run_cache_demo
from tests.fakes import fake_chat


def test_same_interface_accepts_a_deterministic_model() -> None:
    result, usage = run_provider(
        "openai",
        model=fake_chat("riesgo alto; escalar al supervisor regional"),
        identity={"provider": "fake", "model": "scripted"},
    )
    assert result["incident_id"] == "MEX-1842"
    assert result["model"]["model"] == "scripted"
    assert usage["call_count"] == 1


def test_few_shot_examples_are_real_messages() -> None:
    plain, few_shot = build_prompts()
    assert [item.type for item in plain.format_messages(ticket="x")] == [
        "system",
        "human",
    ]
    roles = [item.type for item in few_shot.format_messages(ticket="x")]
    assert roles == ["system", "human", "ai", "human", "ai", "human"]

    result, usage = run_demo(fake_chat("billing", "tipo=billing; prioridad=media"), "openai")
    assert len(result["with_two_examples"]["messages"]) == 6
    assert usage["call_count"] == 2


def test_invoke_stream_and_batch_keep_the_batch_order() -> None:
    model = fake_chat("invoke", "stream", "batch-0", "batch-1", "batch-2")
    result, usage = run_modes(model, "openai")
    assert result["stream"]["chunk_count"] >= 1
    assert [item["index"] for item in result["batch"]["ordered_responses"]] == [0, 1, 2]
    assert model.call_count == 5
    assert usage["call_count"] == 5


def test_cache_hit_does_not_issue_a_second_request() -> None:
    result, usage = run_cache_demo(fake_chat("primera", "entrada distinta"), "openai")
    assert [item["cache"] for item in result["calls"]] == ["miss", "hit", "miss"]
    assert [item["provider_request_count"] for item in result["calls"]] == [1, 1, 2]
    assert result["provider_requests"] == 2
    assert usage["call_count"] == 3
    assert usage["calls"][1]["cached"] is True


def test_section_1_exercise_validates_batch_and_cache_without_secrets() -> None:
    model = fake_chat(
        AIMessage(content="type=delay;priority=high"),
        AIMessage(content="type=damage;priority=medium"),
        AIMessage(content="type=billing;priority=low"),
        AIMessage(content="type=delay;priority=high"),
    )
    rows = classify_batch(model, ["retraso", "caja rota", "cargo"])
    assert [row.type for row in rows] == ["delay", "damage", "billing"]
    assert {row.priority for row in rows} <= {"low", "medium", "high"}

    probe = cache_probe(model, "otro retraso")
    assert probe["cache_hit"] is True
    assert probe["calls_after_first"] == probe["calls_after_second"] == 4
    assert "sk-ant-" not in str(rows) + str(probe)
