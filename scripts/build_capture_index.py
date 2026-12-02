"""Genera el índice del repo exclusivamente desde manifiestos capturados."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = REPO_ROOT / "artifacts" / "captures"


def scalar_values(value: Any, prefix: str = "result") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key, child in value.items():
            if key in {"usage", "fictional_data_notice"}:
                continue
            rows.extend(scalar_values(child, f"{prefix}.{key}"))
        return rows
    if isinstance(value, list):
        rows = []
        for index, child in enumerate(value[:3]):
            rows.extend(scalar_values(child, f"{prefix}[{index}]"))
        return rows
    if value is None or isinstance(value, (str, int, float, bool)):
        rendered = value
        if isinstance(rendered, str) and len(rendered) > 120:
            rendered = rendered[:117] + "…"
        return [(prefix, rendered)]
    return []


def main() -> None:
    lines = [
        "# Índice de capturas reales",
        "",
        "Generado desde `manifest.json`, `usage.json` y `result.json`; los archivos de evidencia no se editan.",
    ]
    folders = sorted(path.parent for path in CAPTURE_ROOT.glob("lc-*/*/manifest.json"))
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        usage = json.loads((folder / "usage.json").read_text(encoding="utf-8"))
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        command = (folder / "command.txt").read_text(encoding="utf-8").strip()
        model = manifest.get("model") or {}
        model_name = model.get("display_model") or model.get("model") or "sin modelo"
        digest = model.get("digest") or "n/a"
        relative = folder.relative_to(REPO_ROOT).as_posix()
        lines.extend(
            (
                "",
                f"## {folder.parent.name} · {manifest.get('provider')}",
                "",
                f"- Evidencia: [`{relative}`]({relative}/)",
                f"- Comando: `{command}`",
                f"- Fecha UTC: `{manifest.get('captured_at_utc')}`",
                f"- Modelo: `{model_name}` · digest `{digest}`",
                f"- Python: `{manifest.get('python')}` · llamadas registradas: `{usage.get('call_count', 0)}`",
            )
        )
        packages = manifest.get("packages") or {}
        lines.append("- Paquetes: " + ", ".join(f"`{name}=={ver}`" for name, ver in packages.items()))
        values = scalar_values(result.get("result", result))[:5]
        if values:
            lines.append("- Valores clave: " + "; ".join(f"`{key}={value}`" for key, value in values))
        if manifest.get("provider") == "claude-sub":
            lines.append("- No narrar tokens, caché, costo o latencia como cifras de la API de Anthropic.")
    destination = CAPTURE_ROOT / "INDEX.md"
    destination.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Índice generado: {destination} ({len(folders)} capturas)")


if __name__ == "__main__":
    main()
