"""Fábricas explícitas para los proveedores del curso y la ruta local opcional."""

from __future__ import annotations

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_anthropic import ChatAnthropic
from langchain_claude_agent_sdk import ChatClaudeAgent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .claude_sub import ClaudeSubscriptionLangGraphModel
from .config import (
    ANTHROPIC_MODEL,
    CLAUDE_SUB_MAX_TURNS,
    CLAUDE_SUB_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    OPENAI_EMBED_MODEL,
    OPENAI_MODEL,
    choose_provider,
)


def chat_model(
    provider: str | None = None,
    *,
    max_tokens: int = 256,
    capability: Literal["chat", "langgraph"] = "chat",
) -> BaseChatModel:
    """Devuelve chat Claude/OpenAI o la ruta Ollama opcional con interfaz común.

    ``max_tokens`` no puede imponerse mediante Claude Agent SDK. En
    ``claude-sub`` se limita a un turno y el parámetro se conserva solamente
    para que la firma sea estable entre proveedores.
    """
    selected = choose_provider(provider)
    if selected == "anthropic":
        return ChatAnthropic(model=ANTHROPIC_MODEL, max_tokens=max_tokens)
    if selected == "openai":
        return ChatOpenAI(
            model=OPENAI_MODEL,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
        )
    if selected == "claude-sub":
        if capability == "langgraph":
            return ClaudeSubscriptionLangGraphModel(max_tokens=max_tokens)
        return ChatClaudeAgent(
            model_name=CLAUDE_SUB_MODEL,
            max_turns=CLAUDE_SUB_MAX_TURNS,
            # Chat plano debe comportarse como modelo, no como agente de código:
            # sin esto Claude Code puede leer archivos que no estaban en el prompt.
            extra_options={
                "tools": [],
                "mcp_servers": {},
                "strict_mcp_config": True,
                "setting_sources": [],
            },
            # El probe del adaptador 0.2.0 no reconoce `claude.cmd` en Windows.
            # El SDK valida su binario incluido durante la primera invocación.
            validate_cli_on_init=False,
        )
    return ChatOllama(
        model=OLLAMA_CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        reasoning=False,
        num_predict=max_tokens,
    )


def unified_chat_model(
    provider: str | None = None,
    *,
    max_tokens: int = 256,
    capability: Literal["chat", "langgraph"] = "chat",
) -> BaseChatModel:
    """Misma selección mediante la interfaz unificada de LangChain."""
    selected = choose_provider(provider)
    if selected == "anthropic":
        return init_chat_model(
            ANTHROPIC_MODEL,
            model_provider="anthropic",
            max_tokens=max_tokens,
        )
    if selected == "openai":
        return init_chat_model(
            OPENAI_MODEL,
            model_provider="openai",
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
        )
    if selected == "claude-sub":
        return chat_model(selected, max_tokens=max_tokens, capability=capability)
    return init_chat_model(
        OLLAMA_CHAT_MODEL,
        model_provider="ollama",
        base_url=OLLAMA_BASE_URL,
        reasoning=False,
        num_predict=max_tokens,
    )


def local_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def embeddings_model(provider: str = "openai") -> OpenAIEmbeddings | OllamaEmbeddings:
    """Embeddings de OpenAI para el curso; Ollama queda como ruta opcional."""
    if provider == "openai":
        return OpenAIEmbeddings(model=OPENAI_EMBED_MODEL)
    if provider == "ollama":
        return local_embeddings()
    raise ValueError(f"Proveedor de embeddings no soportado: {provider}")
