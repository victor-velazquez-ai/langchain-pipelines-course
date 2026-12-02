"""Recaptura las 24 demos, una por una, para un proveedor de chat."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LESSONS = [
    *(f"lc-1-{lesson}" for lesson in range(1, 5)),
    *(f"lc-2-{lesson}" for lesson in range(1, 5)),
    *(f"lc-3-{lesson}" for lesson in range(1, 3)),
    *(f"lc-4-{lesson}" for lesson in range(1, 6)),
    *(f"lc-5-{lesson}" for lesson in range(1, 5)),
    *(f"lc-6-{lesson}" for lesson in range(1, 5)),
    "lc-7-1",
]
NO_MODEL = {"lc-4-1", "lc-4-2", "lc-7-1"}
OPENAI_ONLY = {"lc-4-3", "lc-4-4"}
CLAUDE_MAIN_WITH_OPENAI = {"lc-1-1", "lc-2-4", "lc-4-5"}


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_memory_mib() -> int | None:
    """Usa la API de Windows cuando Get-Counter no está disponible."""
    if os.name != "nt":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return round(status.ullAvailPhys / 1024 / 1024)


def wait_for_memory(minimum_mib: int = 3500) -> None:
    while True:
        available = available_memory_mib()
        if available is None or available > minimum_mib:
            return
        print(f"RAM disponible: {available} MiB; esperando 60 s...", flush=True)
        time.sleep(60)


def lesson_command(lesson_id: str, provider: str) -> list[str]:
    module = lesson_id.replace("-", "_")
    command = [
        "uv",
        "run",
        "--frozen",
        "python",
        "-m",
        f"langchain_pipelines_course.lessons.{module}",
    ]
    if lesson_id not in NO_MODEL:
        if provider == "openai" and lesson_id in CLAUDE_MAIN_WITH_OPENAI:
            selected = "claude-sub"
        else:
            selected = "openai" if lesson_id in OPENAI_ONLY else provider
        command.extend(["--provider", selected])
    if lesson_id == "lc-1-1":
        command.extend(["--also-provider", "openai"])
    if lesson_id == "lc-2-4":
        command.extend(["--fallback-provider", "openai"])
    if lesson_id == "lc-4-5":
        command.extend(["--embed-provider", "openai"])
    if lesson_id == "lc-6-4" and os.getenv("LANGSMITH_TRACING", "false").lower() == "true":
        command.append("--langsmith")
    command.append("--capture")
    return command


def command_uses_ollama(command: list[str]) -> bool:
    return "ollama" in command


def latest_usage(lesson_id: str) -> dict[str, object] | None:
    root = REPO_ROOT / "artifacts" / "captures" / lesson_id
    folders = [path for path in root.glob("*") if path.is_dir()]
    if not folders:
        return None
    path = max(folders, key=lambda folder: folder.stat().st_mtime_ns) / "usage.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def api_cost_usd(usage: dict[str, object]) -> float:
    """Lee el total publicado sin sumar dos veces sus llamadas internas."""
    cost = usage.get("cost_usd")
    if isinstance(cost, (int, float)):
        return float(cost)
    by_provider = usage.get("by_provider")
    if isinstance(by_provider, dict):
        return sum(
            api_cost_usd(item)
            for item in by_provider.values()
            if isinstance(item, dict)
        )
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        required=True,
        choices=("anthropic", "openai", "ollama", "claude-sub"),
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="LESSON_ID",
        help="Ejecuta solo estos IDs; admite espacios o valores separados por coma.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        parser.error("ANTHROPIC_API_KEY debe existir en el entorno del proceso.")
    if args.provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY debe existir en el entorno del proceso.")

    requested = {
        lesson_id
        for value in (args.only or [])
        for lesson_id in value.split(",")
        if lesson_id
    }
    unknown = requested - set(LESSONS)
    if unknown:
        parser.error(f"Lecciones desconocidas: {', '.join(sorted(unknown))}")
    selected_lessons = [lesson for lesson in LESSONS if not requested or lesson in requested]

    total_calls = 0
    total_api_cost = 0.0
    max_total_cost = float(os.getenv("RECORDING_BUDGET_USD", "5.00"))
    for position, lesson_id in enumerate(selected_lessons, start=1):
        command = lesson_command(lesson_id, args.provider)
        print(
            f"[{position:02d}/{len(selected_lessons)}] {' '.join(command)}",
            flush=True,
        )
        if args.dry_run:
            continue
        if command_uses_ollama(command):
            wait_for_memory()
        subprocess.run(command, cwd=REPO_ROOT, check=True)
        usage = latest_usage(lesson_id) or {}
        total_calls += int(usage.get("call_count", 0) or 0)
        total_api_cost += api_cost_usd(usage)
        if total_api_cost > max_total_cost:
            raise RuntimeError(
                f"Las capturas excedieron RECORDING_BUDGET_USD={max_total_cost:.2f}."
            )

    if not args.dry_run:
        print(f"Captura completa. Llamadas registradas por las demos: {total_calls}")
        print(f"Costo API registrado: USD {total_api_cost:.6f} / {max_total_cost:.2f}")
        if args.provider == "claude-sub":
            print("Tokens, caché, costo y latencia de Claude Code no son cifras narrables como API.")


if __name__ == "__main__":
    main()
