from __future__ import annotations

from langchain_core.messages import AIMessage

from exercises.s06.solution import get_eta
from langchain_pipelines_course.lessons.lc_6_1 import run_manual_tool_loop
from langchain_pipelines_course.lessons.lc_6_2 import run_agent
from langchain_pipelines_course.lessons.lc_6_3 import run_protected_agent
from langchain_pipelines_course.lessons.lc_6_4 import summarize_source
from tests.fakes import fake_chat


def call(name: str, args: dict[str, str], identifier: str) -> dict[str, object]:
    return {"name": name, "args": args, "id": identifier, "type": "tool_call"}


def test_manual_tool_loop_keeps_tool_call_id() -> None:
    model = fake_chat(
        AIMessage(
            content="",
            tool_calls=[call("get_shipment_status", {"shipment_id": "MEX-1842"}, "call_1")],
        ),
        AIMessage(content="MEX-1842 está retrasado."),
    )
    result, usage = run_manual_tool_loop(model, "ollama")
    assert result["tool_call_id_matches"] is True
    assert result["model_invocations"] == 2
    assert usage["call_count"] == 2


def test_create_agent_executes_three_real_tools() -> None:
    model = fake_chat(
        AIMessage(
            content="",
            tool_calls=[
                call("get_shipment_status", {"shipment_id": "MEX-1842"}, "call_s"),
                call("get_policy", {"policy_id": "POL-DELAY"}, "call_p"),
                call("get_invoice", {"invoice_id": "INV-1001"}, "call_i"),
            ],
        ),
        AIMessage(content="Revisión completa sin prometer compensación."),
    )
    result, usage = run_agent(model, "openai")
    assert result["distinct_tools"] == ["get_shipment_status", "get_policy", "get_invoice"]
    assert result["tool_result_count"] == 3
    assert usage["call_count"] == 2


def test_middleware_blocks_third_tool_and_removes_original_pii() -> None:
    model = fake_chat(
        AIMessage(
            content="",
            tool_calls=[call("lookup_limited_shipment", {"shipment_id": "MEX-1842"}, "call_1")],
        ),
        AIMessage(
            content="",
            tool_calls=[call("lookup_limited_shipment", {"shipment_id": "MEX-2017"}, "call_2")],
        ),
        AIMessage(
            content="",
            tool_calls=[call("lookup_limited_shipment", {"shipment_id": "MEX-2231"}, "call_3")],
        ),
        AIMessage(content="El límite impidió completar la tercera consulta."),
    )
    result, _ = run_protected_agent(model, "ollama")
    assert result["executed_tool_calls"] == 2
    assert result["third_call_blocked"] is True
    assert result["original_email_absent"] is True
    assert result["original_card_absent"] is True


def test_eta_exercise_tool_uses_fictional_dataset() -> None:
    assert '"shipment_id": "MEX-1842"' in get_eta.invoke({"shipment_id": "MEX-1842"})


def test_trace_summary_marks_no_new_call_and_human_boundary() -> None:
    payload = {
        "result": {
            "messages": [{"type": "human"}, {"type": "ai"}, {"type": "tool"}],
            "agent_rounds": 1,
            "tool_result_count": 1,
            "tool_sequence": ["get_shipment_status"],
        }
    }
    summary = summarize_source(
        payload,
        {"provider": "ollama", "model": {"model": "qwen3:4b"}, "commit": "abc", "worktree_dirty": True},
        {
            "calls": [{"latency_seconds": 0.25}],
            "input_tokens": 12,
            "output_tokens": 4,
            "metrics_narratable_as_api": True,
            "cost_usd": 0,
        },
        None,
    )
    assert summary["new_model_calls"] == 0
    assert "aprob" in summary["human_in_the_loop_boundary"].lower()
