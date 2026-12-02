"""lc-6-2 · El mismo loop operado por create_agent."""

from __future__ import annotations

import time
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider, text_content
from langchain_pipelines_course.lessons.s06.meridian_tools import (
    get_invoice,
    get_policy,
    get_shipment_status,
    message_record,
)
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-6-2"
TOOLS = (get_shipment_status, get_policy, get_invoice)

SYSTEM_PROMPT = (
    "Eres el asistente interno de Meridian Logistics, empresa ficticia. Consulta las "
    "tools; no inventes estado, política ni factura. Si el envío está retrasado, revisa "
    "POL-DELAY y la factura indicada. No prometas compensaciones."
)


def build_agent(model: Any) -> Any:
    return create_agent(model=model, tools=list(TOOLS), system_prompt=SYSTEM_PROMPT)


def run_agent(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    request = (
        "Atiende MEX-1842. Primero consulta su estado. Si está retrasado, consulta "
        "POL-DELAY e INV-1001; luego entrega una recomendación breve con los tres datos."
    )
    started = time.perf_counter()
    state = build_agent(model).invoke(
        {"messages": [HumanMessage(content=request)]},
        config={"recursion_limit": 14},
    )
    elapsed = time.perf_counter() - started
    messages = state["messages"]
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    ledger = UsageLedger(provider)
    for index, message in enumerate(ai_messages, start=1):
        ledger.record(f"agent_round:{index}", message, elapsed / max(len(ai_messages), 1))

    tool_names = [
        call["name"]
        for message in ai_messages
        for call in message.tool_calls
    ]
    final_message = ai_messages[-1]
    claude_code_calls = sum(
        int(message.response_metadata.get("claude_code_call_count", 0) or 0)
        for message in ai_messages
    )
    result = {
        "request": request,
        "messages": [message_record(message) for message in messages],
        "tool_sequence": tool_names,
        "distinct_tools": list(dict.fromkeys(tool_names)),
        "agent_rounds": len(ai_messages),
        "tool_result_count": sum(message.type == "tool" for message in messages),
        "final_answer": text_content(final_message),
        "claude_code_subscription_calls": claude_code_calls,
        "boundary": (
            "create_agent decide el orden; estado durable, pausa y aprobación humana "
            "continúan en LangGraph."
        ),
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    capability = "langgraph" if provider == "claude-sub" else "chat"
    result, usage = run_agent(
        chat_model(provider, max_tokens=300, capability=capability),
        provider,
    )
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_6_2 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 300, "recursion_limit": 14, "run_budget_usd": 0.25},
    )


if __name__ == "__main__":
    main()
