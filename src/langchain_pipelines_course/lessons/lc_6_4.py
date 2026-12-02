"""lc-6-4 · Lee la evidencia del agente y marca la frontera con LangGraph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.meridian import REPO_ROOT

LESSON_ID = "lc-6-4"


def latest_agent_capture(provider: str) -> Path:
    root = REPO_ROOT / "artifacts" / "captures" / "lc-6-2"
    candidates = sorted(root.glob(f"*-{provider}")) if root.exists() else []
    if not candidates:
        raise FileNotFoundError(
            f"Primero captura lc-6-2 con --provider {provider} --capture."
        )
    return candidates[-1]


def summarize_source(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    usage: dict[str, Any],
    langsmith: dict[str, Any] | None,
) -> dict[str, Any]:
    agent_result = payload["result"]
    messages = agent_result["messages"]
    return {
        "source_lesson": "lc-6-2",
        "source_provider": manifest["provider"],
        "source_model": manifest["model"],
        "source_commit": manifest.get("commit"),
        "source_worktree_dirty": manifest.get("worktree_dirty"),
        "trace_tree": {
            "model_rounds": agent_result["agent_rounds"],
            "tool_results": agent_result["tool_result_count"],
            "message_types": [message["type"] for message in messages],
            "tool_sequence": agent_result["tool_sequence"],
        },
        "latency_seconds": round(
            sum(float(call.get("latency_seconds", 0)) for call in usage.get("calls", [])),
            4,
        ),
        "tokens": {
            "input": usage.get("input_tokens", 0),
            "output": usage.get("output_tokens", 0),
            "narratable_as_api": usage.get("metrics_narratable_as_api", True),
        },
        "cost_usd": usage.get("cost_usd", 0),
        "langsmith": langsmith or {"available": False, "reason": "sin cuenta/traza configurada"},
        "human_in_the_loop_boundary": (
            "Aprobar o rechazar un crédito antes de aplicarlo requiere pausa, estado "
            "durable y reanudación: esa decisión continúa en LangGraph."
        ),
        "new_model_calls": 0,
    }


def main() -> None:
    parser = parser_for(LESSON_ID)
    parser.add_argument("--langsmith", action="store_true")
    args = parser.parse_args()
    provider = selected_provider(args)
    source = latest_agent_capture(provider)
    payload = json.loads((source / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    usage_source = json.loads((source / "usage.json").read_text(encoding="utf-8"))
    langsmith_path = source / "langsmith.json"
    langsmith = (
        json.loads(langsmith_path.read_text(encoding="utf-8"))
        if args.langsmith and langsmith_path.exists()
        else None
    )
    result = summarize_source(payload, manifest, usage_source, langsmith)
    usage = {
        "provider": provider,
        "call_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "reused_capture": source.relative_to(REPO_ROOT).as_posix(),
        "metrics_narratable_as_api": provider != "claude-sub",
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_6_4 "
        f"--provider {provider}"
        + (" --langsmith" if args.langsmith else "")
        + (" --capture" if args.capture else "")
    )
    inputs = [source / "result.json", source / "manifest.json", source / "usage.json"]
    if langsmith is not None:
        inputs.append(langsmith_path)
    publish_result(
        LESSON_ID,
        provider,
        result,
        usage,
        capture=args.capture,
        command=command,
        input_files=inputs,
        parameters={"langsmith_requested": args.langsmith, "new_model_calls": 0},
        langsmith=langsmith,
    )


if __name__ == "__main__":
    main()
