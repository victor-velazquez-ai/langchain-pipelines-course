"""lc-2-1 · El pipe y las formas visibles entre sus etapas."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider, text_content
from langchain_pipelines_course.models import chat_model

OPERATOR_NOTE = (
    "MEX-1842 continúa retenido en inspección aduanal. El envío premium acumula "
    "31 horas de retraso. No existe fecha confirmada de liberación."
)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Resume notas ficticias de Meridian. Devuelve dos frases: hecho "
                "verificable y siguiente acción; no inventes fechas.",
            ),
            ("human", "Nota del operador:\n{note}"),
        ]
    )


def run_pipeline(model: Any, provider: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = build_prompt()
    rendered = prompt.invoke({"note": OPERATOR_NOTE})
    observed: dict[str, Any] = {}
    ledger = UsageLedger(provider)
    started = time.perf_counter()

    def observe_message(message: Any) -> Any:
        observed["message"] = message
        ledger.record("pipe", message, time.perf_counter() - started)
        return message

    chain = prompt | model | RunnableLambda(observe_message) | StrOutputParser()
    output = str(chain.invoke({"note": OPERATOR_NOTE}))
    ai_message = observed["message"]
    return (
        {
            "boundaries": [
                {"stage": "input", "type": "dict", "value": {"note": OPERATOR_NOTE}},
                {
                    "stage": "prompt",
                    "type": type(rendered).__name__,
                    "value": [
                        {"role": item.type, "content": text_content(item)}
                        for item in rendered.to_messages()
                    ],
                },
                {
                    "stage": "model",
                    "type": type(ai_message).__name__,
                    "value": text_content(ai_message),
                },
                {"stage": "parser", "type": type(output).__name__, "value": output},
            ],
            "final_output": output,
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-2-1")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_pipeline(chat_model(provider, max_tokens=140), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_2_1 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-2-1",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 140, "parser": "StrOutputParser"},
    )


if __name__ == "__main__":
    main()
