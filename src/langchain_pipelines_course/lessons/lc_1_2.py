"""lc-1-2 · Mensajes explícitos y un prompt few-shot inspeccionable."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import (
    invoke_timed,
    parser_for,
    selected_provider,
    text_content,
)
from langchain_pipelines_course.models import chat_model

TICKET = (
    "La factura INV-1004 incluye dos veces el recargo aduanal del envío MEX-1842. "
    "El cliente solicita revisión."
)
SYSTEM = SystemMessage(
    "Clasifica la excepción de Meridian como delay, damage o billing. "
    "Devuelve tipo, prioridad y una razón breve."
)


def build_prompts() -> tuple[ChatPromptTemplate, ChatPromptTemplate]:
    without_examples = ChatPromptTemplate.from_messages(
        [SYSTEM, ("human", "{ticket}")]
    )
    with_examples = ChatPromptTemplate.from_messages(
        [
            SYSTEM,
            HumanMessage("El envío premium MEX-1000 lleva treinta horas retenido."),
            AIMessage("tipo=delay; prioridad=alta; razón=retraso premium mayor a 24 horas"),
            HumanMessage("La caja de MEX-1001 llegó perforada y faltan dos piezas."),
            AIMessage("tipo=damage; prioridad=alta; razón=daño físico con faltante"),
            ("human", "{ticket}"),
        ]
    )
    return without_examples, with_examples


def prompt_without_examples() -> ChatPromptTemplate:
    """Nombre explícito usado por el check público del ejercicio."""
    return build_prompts()[0]


def prompt_with_examples() -> ChatPromptTemplate:
    """Devuelve el prompt cuyos ejemplos son mensajes Human/AI reales."""
    return build_prompts()[1]


def serialize_messages(messages: list[Any]) -> list[dict[str, str]]:
    return [
        {
            "type": message.type,
            "role": message.type,
            "content": text_content(message),
        }
        for message in messages
    ]


def run_demo(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    ledger = UsageLedger(provider)
    plain_prompt, few_shot_prompt = build_prompts()
    plain_messages = plain_prompt.format_messages(ticket=TICKET)
    few_shot_messages = few_shot_prompt.format_messages(ticket=TICKET)

    plain = invoke_timed(model, plain_messages, ledger, "sin_ejemplos")
    few_shot = invoke_timed(model, few_shot_messages, ledger, "con_dos_ejemplos")
    plain_text = text_content(plain)
    few_shot_text = text_content(few_shot)
    return (
        {
            "ticket": TICKET,
            "without_examples": {
                "messages": serialize_messages(plain_messages),
                "response": plain_text,
            },
            "with_two_examples": {
                "messages": serialize_messages(few_shot_messages),
                "response": few_shot_text,
            },
            "output_changed": plain_text != few_shot_text,
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-1-2")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_demo(chat_model(provider, max_tokens=160), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_1_2 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-1-2",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 160, "few_shot_examples": 2},
    )


if __name__ == "__main__":
    main()
