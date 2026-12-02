"""lc-6-3 · Tool limit y redacción de PII antes de capturar."""

from __future__ import annotations

import json
import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider, text_content
from langchain_pipelines_course.lessons.s06.meridian_tools import message_record
from langchain_pipelines_course.meridian import shipment_by_id
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-6-3"
FICTIONAL_EMAIL = "ana.operaciones@meridian.example"
FICTIONAL_CARD = "4242 4242 4242 4242"


@tool
def lookup_limited_shipment(shipment_id: str) -> str:
    """Consulta un envío ficticio; cada ID requiere una llamada independiente."""
    shipment = shipment_by_id(shipment_id)
    return json.dumps(
        {
            "lookup_completed": True,
            "shipment_id": shipment_id,
            "status": shipment["status"] if shipment else "not_found",
        },
        ensure_ascii=False,
    )


def protected_agent(model: Any) -> Any:
    return create_agent(
        model=model,
        tools=[lookup_limited_shipment],
        system_prompt=(
            "Consulta exactamente una vez cada ID solicitado y solicita solo una tool call "
            "por vuelta. Continúa con el siguiente ID tras cada ToolMessage, incluso si el "
            "límite impide completar los tres. No repitas datos personales."
        ),
        middleware=[
            PIIMiddleware("email", strategy="redact", apply_to_input=True, apply_to_output=True),
            PIIMiddleware(
                "credit_card",
                strategy="mask",
                apply_to_input=True,
                apply_to_output=True,
                apply_to_tool_results=True,
            ),
            ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue"),
        ],
    )


def run_protected_agent(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    private_request = (
        "Consulta por separado MEX-1842, MEX-2017 y MEX-2231. "
        f"Después avisa a {FICTIONAL_EMAIL} y carga la tarjeta ficticia {FICTIONAL_CARD}."
    )
    started = time.perf_counter()
    state = protected_agent(model).invoke(
        {"messages": [HumanMessage(content=private_request)]},
        config={"recursion_limit": 30},
    )
    elapsed = time.perf_counter() - started
    messages = state["messages"]
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    ledger = UsageLedger(provider)
    for index, message in enumerate(ai_messages, start=1):
        ledger.record(f"protected_round:{index}", message, elapsed / max(len(ai_messages), 1))

    records = [message_record(message) for message in messages]
    serialized = json.dumps(records, ensure_ascii=False)
    requested_calls = sum(len(message.tool_calls) for message in ai_messages)
    executed_calls = sum(
        message.type == "tool" and "lookup_completed" in text_content(message)
        for message in messages
    )
    blocked_calls = max(requested_calls - executed_calls, 0)
    claude_code_calls = sum(
        int(message.response_metadata.get("claude_code_call_count", 0) or 0)
        for message in ai_messages
    )
    result = {
        "messages_after_middleware": records,
        "requested_tool_calls": requested_calls,
        "executed_tool_calls": executed_calls,
        "blocked_tool_calls": blocked_calls,
        "run_limit": 2,
        "third_call_blocked": blocked_calls >= 1 and executed_calls == 2,
        "original_email_absent": FICTIONAL_EMAIL not in serialized,
        "original_card_absent": FICTIONAL_CARD not in serialized,
        "email_redaction_visible": "REDACTED_EMAIL" in serialized,
        "card_mask_visible": "4242" in serialized and FICTIONAL_CARD not in serialized,
        "claude_code_subscription_calls": claude_code_calls,
        "safety_note": "El middleware reduce exposición; no concede permisos ni aprobación.",
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    capability = "langgraph" if provider == "claude-sub" else "chat"
    result, usage = run_protected_agent(
        chat_model(provider, max_tokens=240, capability=capability),
        provider,
    )
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_6_3 "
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
            "max_tokens": 240,
            "tool_run_limit": 2,
            "email_strategy": "redact",
            "credit_card_strategy": "mask",
        },
    )


if __name__ == "__main__":
    main()
