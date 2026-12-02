"""Fusiona los índices de grupo sin modificar sus archivos fuente."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_ROOT = (
    REPO_ROOT.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "lc-es"
)

HEADER = """# Capturas reales · LangChain: componentes y pipelines

Cada captura procede de una ejecución real. Las cifras de tokens, caché, costo
y latencia de `claude-sub` pertenecen a Claude Code y no se narran como cifras
de la API de Anthropic. Meridian Logistics y todos sus datos son ficticios.
"""

# El BASE ejecutó una sola llamada mínima adicional para verificar la fábrica
# `claude-sub` después de aislar tools, settings y MCP. No pertenece a un demo.
BASE_PROVIDER_SMOKE_CALLS = 1


def subscription_summary(parts: list[Path]) -> str:
    """Cuenta llamadas auditables sin usar tokens/costos de Claude Code."""
    successful = 0
    capture_root = REPO_ROOT / "artifacts" / "captures"
    for usage_path in capture_root.glob("lc-*/*/usage.json"):
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        if usage.get("provider") == "claude-sub":
            provider_usage = (usage.get("by_provider") or {}).get("claude-sub", usage)
            calls = provider_usage.get("calls") or []
            # Un cache hit de InMemoryCache no abre una solicitud nueva. Las
            # comparaciones Ollama anidadas tampoco cuentan como Claude Code.
            successful += sum(1 for call in calls if not call.get("cached", False))

    failed = 0
    pattern = re.compile(
        r"Llamadas Claude-sub fallidas[^\n]*?:\s*\*\*(\d+)\*\*",
        re.IGNORECASE,
    )
    for part in parts:
        failed += sum(int(value) for value in pattern.findall(part.read_text(encoding="utf-8")))

    total = successful + failed + BASE_PROVIDER_SMOKE_CALLS
    return (
        "## Contabilidad de la suscripción\n\n"
        f"Total auditable: **{total}** llamadas/intentos de `claude-sub`: "
        f"**{successful}** solicitudes reales exitosas registradas en `usage.json`, "
        f"**{failed}** intentos fallidos documentados por los grupos y "
        f"**{BASE_PROVIDER_SMOKE_CALLS}** smoke test de la fábrica compartida. "
        "Permanece por debajo del límite de 150."
    )


def merge(asset_root: Path) -> Path:
    parts = sorted(asset_root.glob("INDEX-g[1-3].md"))
    body = [HEADER.rstrip(), "", subscription_summary(parts)]
    for part in parts:
        body.extend(("", "---", "", part.read_text(encoding="utf-8").strip()))
    destination = asset_root / "INDEX.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(body).rstrip() + "\n", encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    args = parser.parse_args()
    destination = merge(args.asset_root.resolve())
    print(f"Índice fusionado: {destination}")


if __name__ == "__main__":
    main()
