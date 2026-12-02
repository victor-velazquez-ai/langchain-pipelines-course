"""Configuración, elección de proveedor y preflight reproducible."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import urllib.request
from importlib.metadata import version
from typing import Any, Literal

Provider = Literal["anthropic", "openai", "ollama", "claude-sub"]

ANTHROPIC_MODEL = "claude-haiku-5-5"
OPENAI_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma:300m")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CLAUDE_SUB_MODEL = os.getenv("CLAUDE_SUB_MODEL", "haiku")
CLAUDE_SUB_DISPLAY_MODEL = "Claude Haiku 5.5"
CLAUDE_SUB_MAX_TURNS = int(os.getenv("CLAUDE_SUB_MAX_TURNS", "4"))
PACKAGES = (
    "langchain",
    "langchain-core",
    "langchain-anthropic",
    "langchain-openai",
    "langchain-ollama",
    "langchain-text-splitters",
    "langsmith",
    "pydantic",
    "langchain-claude-agent-sdk",
    "claude-agent-sdk",
    "numpy",
)


def choose_provider(requested: str | None = None) -> Provider:
    """Respeta la elección; Ollama solo se activa de forma explícita."""
    if requested:
        if requested not in {"anthropic", "openai", "ollama", "claude-sub"}:
            raise ValueError(f"Proveedor no soportado: {requested}")
        if requested == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY no está definida.")
        if requested == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY no está definida.")
        return requested  # type: ignore[return-value]
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "claude-sub"


def claude_cli_identity() -> dict[str, Any]:
    """Describe el CLI sin abrir una sesión ni exponer sus credenciales."""
    executable = shutil.which("claude") or shutil.which("claude.cmd")
    if not executable:
        raise RuntimeError("No se encontró el CLI `claude` en PATH.")
    completed = subprocess.run(
        [executable, "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {
        "cli": "claude",
        "cli_version": completed.stdout.strip(),
        "requested_alias": CLAUDE_SUB_MODEL,
        "display_model": CLAUDE_SUB_DISPLAY_MODEL,
        "max_turns": CLAUDE_SUB_MAX_TURNS,
        "adapter": "langchain-claude-agent-sdk",
        "adapter_version": version("langchain-claude-agent-sdk"),
        "metrics_narratable_as_api": False,
    }


def ollama_json(path: str, timeout: float = 10) -> dict[str, Any]:
    url = f"{OLLAMA_BASE_URL.rstrip('/')}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def ollama_models() -> dict[str, dict[str, Any]]:
    payload = ollama_json("/api/tags")
    return {item["name"]: item for item in payload.get("models", [])}


def model_identity(provider: str) -> dict[str, Any]:
    if provider in {"none", "sin-modelo", "no-model"}:
        return {"provider": provider, "model": None, "digest": None}
    if provider == "anthropic":
        return {"provider": "anthropic", "model": ANTHROPIC_MODEL, "digest": None}
    if provider == "openai":
        return {"provider": "openai", "model": OPENAI_MODEL, "digest": None}
    if provider == "claude-sub":
        return {"provider": "claude-sub", **claude_cli_identity()}
    if provider != "ollama":
        raise ValueError(f"Proveedor no soportado para identidad: {provider}")
    models = ollama_models()
    item = models.get(OLLAMA_CHAT_MODEL, {})
    return {
        "provider": "ollama",
        "model": OLLAMA_CHAT_MODEL,
        "digest": item.get("digest"),
        "size": item.get("size"),
    }


def preflight(provider: str | None = None) -> dict[str, Any]:
    selected = choose_provider(provider)
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "provider": selected,
        "chat": model_identity(selected),
        "run_budget_usd": float(os.getenv("RUN_BUDGET_USD", "0.10")),
        "recording_budget_usd": float(os.getenv("RECORDING_BUDGET_USD", "5.00")),
    }
    if selected == "ollama":
        models = ollama_models()
        embed = models.get(OLLAMA_EMBED_MODEL, {})
        report["ollama"] = {
            "version": ollama_json("/api/version").get("version"),
            "base_url": OLLAMA_BASE_URL,
            "embedding": {
                "model": OLLAMA_EMBED_MODEL,
                "digest": embed.get("digest"),
                "size": embed.get("size"),
            },
        }
    elif selected == "claude-sub":
        report["claude_sub"] = claude_cli_identity()
    return report


def embedding_identity(provider: str) -> dict[str, Any]:
    """Identidad del modelo de embeddings sin leer ni persistir credenciales."""
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY no está definida.")
        return {"provider": "openai", "model": OPENAI_EMBED_MODEL, "digest": None}
    if provider != "ollama":
        raise ValueError(f"Proveedor de embeddings no soportado: {provider}")
    item = ollama_models().get(OLLAMA_EMBED_MODEL, {})
    return {
        "provider": "ollama",
        "model": OLLAMA_EMBED_MODEL,
        "digest": item.get("digest"),
        "size": item.get("size"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--provider", choices=("anthropic", "openai", "ollama", "claude-sub")
    )
    args = parser.parse_args()
    print(json.dumps(preflight(args.provider), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
