"""lc-5-4 · Chat con historial explícito y ventana visible."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-5-4"
HISTORY_WINDOW = 5

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Eres soporte interno de Meridian Logistics, empresa ficticia. Usa solo "
            "los datos dichos en esta conversación y declara cuando falte evidencia.",
        ),
        MessagesPlaceholder("history", n_messages=HISTORY_WINDOW),
        ("human", "{question}"),
    ]
)

QUESTIONS = (
    "El envío es MEX-1842.",
    "El cliente es Northstar Bikes y el servicio es premium.",
    "El retraso confirmado es de 31 horas.",
    "La causa visible es una inspección aduanal secundaria.",
    "Resume el caso sin prometer una fecha nueva.",
)


def render_turn(history: list[BaseMessage], question: str) -> list[BaseMessage]:
    return PROMPT.invoke({"history": history, "question": question}).to_messages()


def run_chat(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    history: list[BaseMessage] = []
    transcript: list[dict[str, str]] = []
    ledger = UsageLedger(provider)
    last_sent: list[BaseMessage] = []
    history_before_last = 0

    for index, question in enumerate(QUESTIONS, start=1):
        if index == len(QUESTIONS):
            history_before_last = len(history)
        last_sent = render_turn(history, question)
        response = invoke_timed(model, last_sent, ledger, f"turn:{index}")
        answer = text_content(response)
        history.extend([HumanMessage(content=question), AIMessage(content=answer)])
        transcript.append({"turn": str(index), "user": question, "assistant": answer})

    roles = [message.type for message in last_sent]
    result = {
        "turn_count": len(QUESTIONS),
        "history_before_last_turn": history_before_last,
        "history_after_last_turn": len(history),
        "history_window": HISTORY_WINDOW,
        "messages_sent_last_turn_including_system": len(last_sent),
        "conversation_messages_sent_last_turn": len(last_sent) - 1,
        "last_turn_roles": roles,
        "last_turn_contents": [text_content(message) for message in last_sent],
        "transcript": transcript,
        "persistence": "solo esta lista en memoria; no es memoria durable",
    }
    return result, ledger.as_dict()


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    result, usage = run_chat(chat_model(provider, max_tokens=180), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_5_4 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 180, "n_messages": HISTORY_WINDOW, "turns": 5},
    )


if __name__ == "__main__":
    main()
