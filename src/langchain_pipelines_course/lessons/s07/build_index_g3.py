"""Genera INDEX-g3.md solo desde metadata y resultados capturados."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_pipelines_course.capture import VIDEO_ASSETS_ROOT

LESSONS = {f"lc-5-{index}" for index in range(1, 5)} | {
    f"lc-6-{index}" for index in range(1, 5)
} | {"lc-7-1"}
FAILED_CLAUDE_SUB_CALLS = 2  # lc-6-1: el adaptador oficial no produjo una tool única utilizable.


def compact(value: Any) -> str:
    if isinstance(value, bool):
        return "sí" if value else "no"
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def key_values(lesson_id: str, result: dict[str, Any], usage: dict[str, Any]) -> list[str]:
    paths: dict[str, tuple[str, ...]] = {
        "lc-5-1": ("chunk_count", "fact_ids_preserved", "character_retention_ratio"),
        "lc-5-2": ("successful_documents", "failed_documents", "reconciled_total_usd"),
        "lc-5-3": ("validated_sql", "row_limit"),
        "lc-5-4": ("turn_count", "history_before_last_turn", "conversation_messages_sent_last_turn"),
        "lc-6-1": ("model_invocations", "tool_invocations", "tool_call_id_matches"),
        "lc-6-2": ("agent_rounds", "tool_sequence", "tool_result_count"),
        "lc-6-3": ("executed_tool_calls", "blocked_tool_calls", "third_call_blocked"),
        "lc-6-4": ("source_provider", "new_model_calls", "human_in_the_loop_boundary"),
        "lc-7-1": ("legacy_finding_count", "current_source_clean"),
    }
    values = [f"{name}={compact(result.get(name))}" for name in paths[lesson_id]]
    values.append(f"calls={usage.get('call_count', 0)}")
    return values[:5]


def provider_label(manifest: dict[str, Any]) -> str:
    provider = manifest["provider"]
    model = manifest.get("model", {})
    if provider == "claude-sub":
        version = model.get("adapter_version", "desconocida")
        return (
            "Claude Haiku 5.5 · vía Claude Code (suscripción) · adaptador "
            f"langchain-claude-agent-sdk=={version}"
        )
    if provider == "ollama":
        digest = model.get("digest") or "digest no reportado"
        return f"Ollama {model.get('model')} · {digest}"
    if provider == "anthropic":
        return f"Anthropic {model.get('model')}"
    return "sin modelo"


def build_rows() -> list[str]:
    rows: list[str] = []
    for section in ("s05", "s06", "s07"):
        folder = VIDEO_ASSETS_ROOT / section
        for metadata_path in sorted(folder.glob("*.metadata.json")) if folder.exists() else []:
            match = re.match(r"(lc-\d-\d)-(.+)\.metadata\.json$", metadata_path.name)
            if not match or match.group(1) not in LESSONS:
                continue
            lesson_id, provider = match.groups()
            result_path = folder / f"{lesson_id}-{provider}.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            manifest = metadata["manifest"]
            usage = metadata["usage"]
            packages = manifest.get("packages", {})
            versions = ", ".join(
                f"{name}=={packages[name]}"
                for name in ("langchain", "langchain-core", "langchain-claude-agent-sdk")
                if name in packages
            )
            calls = usage.get("call_count", 0) if provider == "claude-sub" else 0
            note = (
                "No narrar tokens, caché, costo ni latencia como cifras de API."
                if provider == "claude-sub"
                else "Métricas de esta corrida real."
            )
            if lesson_id == "lc-5-1":
                note += (
                    " Salida real débil: retuvo 98.49% de los caracteres; "
                    "mostrarlo como límite del prompt, sin editarla."
                )
            values = "; ".join(key_values(lesson_id, payload["result"], usage)).replace("|", "\\|")
            command = metadata["command"].replace("|", "\\|")
            rows.append(
                f"| {lesson_id} | `{section}/{result_path.name}` | `{command}` | "
                f"{provider_label(manifest)} | {versions} | {manifest['captured_at_utc']} | "
                f"{values} | {calls} | {note} |"
            )
    return rows


def main() -> None:
    rows = build_rows()
    lines = [
        "# Índice de capturas · grupo 3",
        "",
        "> Meridian Logistics y todos los datos son ficticios. Este índice se genera desde capturas reales sin editar.",
        "",
        "| Lección | Archivo | Comando exacto | Proveedor, modelo y digest/adaptador | Versiones | Fecha UTC | Valores clave | Llamadas Claude-sub | Nota |",
        "|---|---|---|---|---|---|---|---:|---|",
        *rows,
        "",
        f"Capturas registradas: **{len(rows)}**.",
        f"Llamadas Claude-sub exitosas registradas en manifests: **{sum(int(row.split('|')[-3].strip()) for row in rows)}**." if rows else "Llamadas Claude-sub exitosas registradas en manifests: **0**.",
        f"Llamadas Claude-sub fallidas documentadas fuera de manifests: **{FAILED_CLAUDE_SUB_CALLS}**.",
        "",
        "## Auditoría de aislamiento de Claude Code",
        "",
        "Tras desactivar las tools implícitas del perfil chat compartido, se contrastaron ",
        "las capturas lc-5-1..lc-5-4 con sus prompts y archivos de entrada. No contienen ",
        "hechos externos: lc-5-1 se limita a F-01..F-04; lc-5-2 coincide campo por campo ",
        "con las facturas; lc-5-3 propone SQL solo desde el esquema y la fila proviene de ",
        "SQLite; lc-5-4 declara ausentes estado, ETA, SLA y compensación. lc-6-1/lc-6-2 ",
        "usan el perfil langgraph y derivan sus hechos de ToolMessages visibles. No se ",
        "recapturó evidencia limpia ni se añadieron llamadas de suscripción.",
        "",
    ]
    destination = VIDEO_ASSETS_ROOT / "INDEX-g3.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
