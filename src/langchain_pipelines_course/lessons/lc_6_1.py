"""lc-6-1 · Abre manualmente una vuelta del protocolo de tools."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.lessons.s06.meridian_tools import (
    get_shipment_status,
    message_record,
)
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-6-1"


def run_manual_tool_loop(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    ledger = UsageLedger(provider)
    bound_model = model.bind_tools([get_shipment_status])
    messages = [
        SystemMessage(
            content="Consulta la tool antes de responder. Los datos de Meridian son ficticios."
        ),
        HumanMessage(content="¿Cuál es el estado confirmado del envío MEX-1842?"),
    ]
    requested = invoke_timed(bound_model, messages, ledger, "model_requests_tool")
    valid_calls = [
        call for call in requested.tool_calls if call["name"] == get_shipment_status.name
    ]
    if not valid_calls:
        raise RuntimeError("El modelo no solicitó get_shipment_status.")
    tool_call = valid_calls[0]

    tool_output = get_shipment_status.invoke(tool_call)
    tool_message = (
        tool_output
        if isinstance(tool_output, ToolMessage)
        else ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])
    )
    messages.extend([requested, tool_message])
    answered = invoke_timed(bound_model, messages, ledger, "model_uses_tool_result")

    result = {
        "tool": {
            "name": get_shipment_status.name,
            "description": get_shipment_status.description,
            "json_schema": get_shipment_status.args_schema.model_json_schema(),
        },
        "first_model_message": message_record(requested),
        "tool_call": tool_call,
        "model_requested_tool_calls": len(requested.tool_calls),
        "duplicate_tool_calls_ignored": max(len(valid_calls) - 1, 0),
        "tool_result": message_record(tool_message),
        "tool_call_id_matches": tool_message.tool_call_id == tool_call["id"],
        "second_model_message": message_record(answered),
        "final_answer": text_content(answered),
        "transport_adapter": requested.response_metadata.get(
            "adapter", "langchain-claude-agent-sdk"
        ),
        "tool_protocol_note": (
            "Claude-sub usa el wrapper BaseChatModel del repo; no se presenta como "
            "tool calling nativo de la API."
            if provider == "claude-sub"
            else "Tool calling del proveedor seleccionado."
        ),
        "model_invocations": 2,
        "tool_invocations": 1,
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    capability = "langgraph" if provider == "claude-sub" else "chat"
    result, usage = run_manual_tool_loop(
        chat_model(provider, max_tokens=220, capability=capability), provider
    )
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_6_1 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={
            "max_tokens": 220,
            "model_calls": 2,
            "tool_calls": 1,
            "claude_sub_wrapper": provider == "claude-sub",
        },
    )


if __name__ == "__main__":
    main()
