"""Fakes pequeñas y deterministas para comprobar contratos, no prosa."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Entrega mensajes predefinidos y admite ``bind_tools`` para agentes."""

    responses: list[AIMessage]
    _index: int = PrivateAttr(default=0)
    _lock: Lock = PrivateAttr(default_factory=Lock)

    @property
    def _llm_type(self) -> str:
        return "scripted-course-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, kwargs
        with self._lock:
            if self._index >= len(self.responses):
                raise AssertionError("El fake recibió más llamadas de las previstas.")
            message = self.responses[self._index]
            self._index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        del tools, tool_choice, kwargs
        return self

    @property
    def call_count(self) -> int:
        return self._index


def fake_chat(*responses: str | AIMessage) -> ScriptedChatModel:
    """Crea un chat cuyo orden y cantidad de respuestas son verificables."""
    messages = [item if isinstance(item, AIMessage) else AIMessage(content=item) for item in responses]
    return ScriptedChatModel(responses=messages)


class StableHashEmbeddings(Embeddings):
    """Vectoriza con SHAKE-256 para tests repetibles y sin NumPy."""

    def __init__(self, size: int = 16) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        values = hashlib.shake_256(text.encode("utf-8")).digest(self.size)
        return [(value - 127.5) / 127.5 for value in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def fake_embeddings(size: int = 16) -> StableHashEmbeddings:
    """Embeddings estables para retrieval sin Ollama, GPU ni dependencias extra."""
    return StableHashEmbeddings(size=size)
