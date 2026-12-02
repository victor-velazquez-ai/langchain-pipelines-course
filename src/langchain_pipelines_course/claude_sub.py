"""Wrapper mínimo de Claude Code para el loop externo de LangGraph.

El adaptador principal conserva sesiones del CLI. En Windows 0.2.0 no pudo
reanudar la segunda vuelta de ``create_agent``; este wrapper serializa el
historial y devuelve tool calls mediante ``claude -p --output-format json``.
No afirma que este protocolo sea tool calling nativo de la API.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from collections.abc import Callable, Sequence
from typing import Any
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from .config import CLAUDE_SUB_MODEL


class ClaudeSubscriptionLangGraphModel(BaseChatModel):
    """Chat model acotado al protocolo de tools que consume ``create_agent``."""

    model_name: str = CLAUDE_SUB_MODEL
    max_tokens: int = 256
    tool_specs: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "claude-code-cli-langgraph"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model_name, "transport": "claude-code-cli"}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        del tool_choice, kwargs
        specs = [convert_to_openai_tool(tool)["function"] for tool in tools]
        return self.model_copy(update={"tool_specs": specs})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, kwargs
        payload, raw = self._invoke_cli(messages)
        calls = [
            {
                "name": item["name"],
                "args": item.get("args", {}),
                "id": f"call_{uuid.uuid4().hex[:20]}",
                "type": "tool_call",
            }
            for item in payload.get("tool_calls", [])
        ]
        model_usage = raw.get("modelUsage") or {}
        resolved_model = next(iter(model_usage), self.model_name)
        message = AIMessage(
            content=payload.get("answer", ""),
            tool_calls=calls,
            response_metadata={
                "model_name": resolved_model,
                "transport": "Claude Code CLI subscription",
                "adapter": "repo BaseChatModel wrapper",
                "claude_code_call_count": 1,
                "num_turns": raw.get("num_turns"),
                "duration_ms": raw.get("duration_ms"),
                "reported_cost_usd": raw.get("total_cost_usd"),
                "metrics_narratable_as_api": False,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _invoke_cli(self, messages: list[BaseMessage]) -> tuple[dict[str, Any], dict[str, Any]]:
        executable = shutil.which("claude") or shutil.which("claude.cmd")
        if not executable:
            raise RuntimeError("No se encontró `claude` o `claude.cmd` en PATH.")
        launcher = Path(executable)
        native = launcher.parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if native.exists():
            executable = str(native)
        names = [spec["name"] for spec in self.tool_specs]
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": names},
                            "args": {"type": "object"},
                        },
                        "required": ["name", "args"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["answer", "tool_calls"],
            "additionalProperties": False,
        }
        history = [
            {
                "type": message.type,
                "content": message.content,
                "tool_calls": getattr(message, "tool_calls", None),
                "tool_call_id": getattr(message, "tool_call_id", None),
            }
            for message in messages
        ]
        prompt = (
            "Actúas como el modelo de decisión dentro de un loop de LangGraph. "
            "No ejecutes herramientas por tu cuenta. Si falta un dato, devuelve una "
            "tool_call con el nombre exacto y sus argumentos. Si el historial ya contiene "
            "el ToolMessage necesario, deja tool_calls vacío y responde en answer.\n\n"
            f"Herramientas disponibles:\n{json.dumps(self.tool_specs, ensure_ascii=False)}\n\n"
            f"Historial:\n{json.dumps(history, ensure_ascii=False, default=str)}"
        )
        completed = subprocess.run(
            [
                executable,
                "-p",
                prompt,
                "--model",
                self.model_name,
                "--output-format",
                "json",
                "--json-schema",
                json.dumps(schema, ensure_ascii=False),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        raw: dict[str, Any] | None = None
        for line in reversed(completed.stdout.splitlines()):
            try:
                candidate = json.loads(line.lstrip("\ufeff"))
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and candidate.get("type") == "result":
                raw = candidate
                break
        if raw is None:
            detail = completed.stderr.strip() or "ninguna línea JSON de tipo result"
            raise RuntimeError(f"Claude Code no devolvió JSON utilizable: {detail}")
        structured = raw.get("structured_output")
        if not isinstance(structured, dict):
            structured = json.loads(raw["result"])
        return structured, raw
