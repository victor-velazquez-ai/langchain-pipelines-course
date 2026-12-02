"""Ayudas comunes para mantener cada demo corto y legible."""

from __future__ import annotations

import argparse
import time
from typing import Any

from langchain_core.messages import BaseMessage

from .budget import UsageLedger
from .config import choose_provider


def parser_for(lesson_id: str, *, provider: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Demo real {lesson_id}")
    if provider:
        parser.add_argument(
            "--provider", choices=("anthropic", "openai", "ollama", "claude-sub")
        )
    parser.add_argument("--capture", action="store_true")
    return parser


def selected_provider(args: argparse.Namespace) -> str:
    return choose_provider(getattr(args, "provider", None))


def invoke_timed(model: Any, value: Any, ledger: UsageLedger, label: str) -> BaseMessage:
    started = time.perf_counter()
    message = model.invoke(value)
    ledger.record(label, message, time.perf_counter() - started)
    return message


def text_content(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)
