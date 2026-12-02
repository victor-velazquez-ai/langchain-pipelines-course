"""Persistencia inmutable de resultados y manifiestos sin secretos."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .config import PACKAGES, model_identity
from .meridian import REPO_ROOT

VIDEO_ASSETS_ROOT = Path(
    os.getenv(
        "LC_VIDEO_ASSETS_ROOT",
        str(REPO_ROOT.parent / "AI-academy-n-coach" / "video-studio" / "assets" / "lc-es"),
    )
)

SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*=\s*\S+"),
    re.compile(r"OPENAI_API_KEY\s*=\s*\S+"),
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"


def _assert_no_secret(text: str) -> None:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        secret = os.getenv(name)
        if secret and secret in text:
            raise RuntimeError("La captura contenía una clave activa y fue rechazada.")
    if any(pattern.search(text) for pattern in SECRET_PATTERNS):
        raise RuntimeError("La captura parece contener un secreto y fue rechazada.")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict[str, Any]:
    git = ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}"]
    commit: str | None = None
    error: str | None = None
    try:
        commit = subprocess.run(
            [*git, "rev-parse", "--verify", "HEAD"], cwd=REPO_ROOT, text=True,
            capture_output=True, check=True,
        ).stdout.strip()
    except OSError as exc:
        error = str(exc)
    except subprocess.CalledProcessError:
        # Un repositorio recién creado puede no tener todavía un primer commit.
        error = "repository has no HEAD commit"
    try:
        dirty = bool(subprocess.run(
            [*git, "status", "--porcelain"], cwd=REPO_ROOT, text=True,
            capture_output=True, check=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        dirty = None
        error = error or str(exc)
    state: dict[str, Any] = {"commit": commit, "worktree_dirty": dirty}
    if error:
        state["git_note"] = error
    return state


def _input_record(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    try:
        display_path = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        display_path = resolved.name
    return {"path": display_path, "sha256": file_hash(resolved)}


def _video_section(lesson_id: str) -> str:
    try:
        section = int(lesson_id.split("-")[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"ID de lección inválido: {lesson_id}") from exc
    return f"s{section:02d}"


def _mirror_video_capture(
    *,
    lesson_id: str,
    provider: str,
    result: dict[str, Any],
    manifest: dict[str, Any],
    usage: dict[str, Any],
    command: str,
    artifact_folder: Path,
    terminal_ansi: str | None,
) -> None:
    """Copia la evidencia sin editar al árbol que consume Video Studio."""
    destination = VIDEO_ASSETS_ROOT / _video_section(lesson_id)
    destination.mkdir(parents=True, exist_ok=True)
    basename = f"{lesson_id}-{provider}"
    metadata = {
        "lesson_id": lesson_id,
        "provider": provider,
        "command": command,
        "artifact_folder": artifact_folder.relative_to(REPO_ROOT).as_posix(),
        "manifest": manifest,
        "usage": usage,
    }
    payloads = {
        destination / f"{basename}.json": _json(result),
        destination / f"{basename}.metadata.json": _json(metadata),
    }
    if terminal_ansi is not None:
        payloads[destination / f"{basename}.ansi"] = terminal_ansi
    for path, content in payloads.items():
        _assert_no_secret(content)
        path.write_text(content, encoding="utf-8")


def save_capture(
    lesson_id: str,
    provider: str,
    command: str,
    result: dict[str, Any],
    usage: dict[str, Any],
    *,
    input_files: list[Path] | None = None,
    parameters: dict[str, Any] | None = None,
    stdout_text: str | None = None,
    stderr_text: str = "",
    checks: str | None = None,
    langsmith: dict[str, Any] | None = None,
    terminal_ansi: str | None = None,
    mirror_video: bool = True,
    model_identity_override: dict[str, Any] | None = None,
) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = REPO_ROOT / "artifacts" / "captures" / lesson_id / f"{timestamp}-{provider}"
    folder.mkdir(parents=True, exist_ok=False)
    stdout = stdout_text if stdout_text is not None else _json(result)
    _assert_no_secret(stdout)
    inputs = [_input_record(path) for path in input_files or []]
    manifest = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        **git_state(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "provider": provider,
        "model": model_identity_override or model_identity(provider),
        "parameters": parameters or {},
        "inputs": inputs,
        "fictional_data": True,
    }
    files = {
        "command.txt": command + "\n",
        "stdout.txt": stdout,
        "stderr.txt": stderr_text,
        "result.json": _json(result),
        "manifest.json": _json(manifest),
        "usage.json": _json(usage),
        "checks.txt": (checks or os.getenv(
            "CAPTURE_CHECK_STATUS", "checks no ejecutados en este proceso"
        )).rstrip() + "\n",
    }
    if langsmith is not None:
        files["langsmith.json"] = _json(langsmith)
    if terminal_ansi is not None:
        files["terminal.ansi"] = terminal_ansi
    for name, content in files.items():
        _assert_no_secret(content)
        (folder / name).write_text(content, encoding="utf-8")
    if mirror_video:
        _mirror_video_capture(
            lesson_id=lesson_id,
            provider=provider,
            result=result,
            manifest=manifest,
            usage=usage,
            command=command,
            artifact_folder=folder,
            terminal_ansi=terminal_ansi,
        )
    return folder


def publish_result(
    lesson_id: str,
    provider: str,
    result: dict[str, Any],
    usage: dict[str, Any],
    *,
    capture: bool,
    command: str,
    input_files: list[Path] | None = None,
    parameters: dict[str, Any] | None = None,
    checks: str | None = None,
    langsmith: dict[str, Any] | None = None,
    terminal_ansi: str | None = None,
    mirror_video: bool = True,
    model_identity_override: dict[str, Any] | None = None,
) -> Path | None:
    payload = {
        "lesson_id": lesson_id,
        "provider": provider,
        "fictional_data_notice": "Meridian Logistics y todos sus datos son ficticios.",
        "result": result,
        "usage": usage,
    }
    text = _json(payload)
    _assert_no_secret(text)
    folder: Path | None = None
    if capture:
        folder = save_capture(
            lesson_id,
            provider,
            command,
            payload,
            usage,
            input_files=input_files,
            parameters=parameters,
            stdout_text=text,
            checks=checks,
            langsmith=langsmith,
            terminal_ansi=terminal_ansi,
            mirror_video=mirror_video,
            model_identity_override=model_identity_override,
        )
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    sys.stdout.write(text)
    return folder
