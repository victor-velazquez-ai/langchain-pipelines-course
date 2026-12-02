"""lc-1-4 · Un cache hit probado por ausencia de una solicitud nueva."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from pydantic import PrivateAttr

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider, text_content
from langchain_pipelines_course.models import chat_model

SYSTEM = SystemMessage(
    "Resume la incidencia ficticia de Meridian en una frase operativa."
)
PROMPT = "MEX-1842 lleva 31 horas de retraso por inspección aduanal."


class CountingChatModel(BaseChatModel):
    """Cuenta generaciones reales por debajo del cache de LangChain."""

    inner: BaseChatModel
    _request_count: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "counting-cache-demo"

    @property
    def request_count(self) -> int:
        return self._request_count

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del kwargs
        self._request_count += 1
        result = self.inner.generate([messages], stop=stop)
        return ChatResult(
            generations=[result.generations[0][0]],
            llm_output=result.llm_output,
        )


def run_cache_demo(
    inner_model: BaseChatModel,
    provider: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model = CountingChatModel(inner=inner_model)
    ledger = UsageLedger(provider)
    prompts = [PROMPT, PROMPT, PROMPT + " "]
    calls: list[dict[str, Any]] = []
    set_llm_cache(InMemoryCache())
    try:
        for index, prompt in enumerate(prompts, start=1):
            before = model.request_count
            started = time.perf_counter()
            response = model.invoke([SYSTEM, HumanMessage(prompt)])
            duration = time.perf_counter() - started
            hit = model.request_count == before
            ledger.record(f"invocation_{index}", response, duration, cached=hit)
            calls.append(
                {
                    "invocation": index,
                    "input": prompt,
                    "cache": "hit" if hit else "miss",
                    "new_provider_requests": model.request_count - before,
                    "provider_request_count": model.request_count,
                    "duration_seconds": duration,
                    "response": text_content(response),
                }
            )
    finally:
        set_llm_cache(None)
    return (
        {
            "calls": calls,
            "provider_requests": model.request_count,
            "cache_cleared": True,
            "scope": "memoria del proceso; no es prompt caching del proveedor",
        },
        ledger.as_dict(),
    )


def main() -> None:
    parser = parser_for("lc-1-4")
    args = parser.parse_args()
    provider = selected_provider(args)
    result, usage = run_cache_demo(chat_model(provider, max_tokens=100), provider)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_1_4 "
        f"--provider {provider}" + (" --capture" if args.capture else "")
    )
    publish_result(
        "lc-1-4",
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        parameters={"max_tokens": 100, "cache": "InMemoryCache"},
    )


if __name__ == "__main__":
    main()
