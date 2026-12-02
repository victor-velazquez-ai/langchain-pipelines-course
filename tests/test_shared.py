from __future__ import annotations

import json

import pytest

from langchain_pipelines_course import capture
from langchain_pipelines_course.config import choose_provider
from langchain_pipelines_course.meridian import load_policy_documents, validate_select
from langchain_pipelines_course.models import chat_model
from tests.fakes import fake_chat, fake_embeddings


def test_provider_default_is_claude_subscription_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert choose_provider() == "claude-sub"
    assert choose_provider("claude-sub") == "claude-sub"


def test_openai_is_second_provider_and_requires_environment_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        choose_provider("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-not-a-real-key")
    assert choose_provider() == "openai"
    assert choose_provider("openai") == "openai"


def test_claude_subscription_chat_disables_builtin_tools() -> None:
    model = chat_model("claude-sub")
    assert model.extra_options == {
        "tools": [],
        "mcp_servers": {},
        "strict_mcp_config": True,
        "setting_sources": [],
    }


def test_fakes_are_deterministic() -> None:
    model = fake_chat("primera", "segunda")
    assert model.invoke("uno").content == "primera"
    assert model.invoke("dos").content == "segunda"
    assert model.call_count == 2
    assert fake_embeddings(8).embed_query("Meridian") == fake_embeddings(8).embed_query("Meridian")


def test_fictional_documents_and_sql_guard() -> None:
    documents = load_policy_documents()
    assert {item.metadata["policy_id"] for item in documents} == {
        "POL-BILLING",
        "POL-DAMAGE",
        "POL-DELAY",
    }
    assert validate_select("SELECT shipment_id FROM shipments;").startswith("SELECT")
    with pytest.raises(ValueError):
        validate_select("DELETE FROM shipments")


def test_capture_contract(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        capture,
        "model_identity",
        lambda provider: {"provider": provider, "model": "fake"},
    )
    folder = capture.save_capture(
        "lc-1-1",
        "ollama",
        "uv run demo",
        {"ok": True},
        {"call_count": 0},
        mirror_video=False,
    )
    expected = {
        "command.txt",
        "stdout.txt",
        "stderr.txt",
        "result.json",
        "manifest.json",
        "usage.json",
        "checks.txt",
    }
    assert expected == {path.name for path in folder.iterdir()}
    assert json.loads((folder / "result.json").read_text(encoding="utf-8")) == {"ok": True}


def test_capture_accepts_explicit_model_identity(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture, "REPO_ROOT", tmp_path)
    identity = {
        "provider": "ollama",
        "model": "embeddinggemma:300m",
        "digest": "fixture-digest",
    }
    folder = capture.save_capture(
        "lc-4-3",
        "ollama",
        "uv run demo",
        {"ok": True},
        {"call_count": 1},
        mirror_video=False,
        model_identity_override=identity,
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == identity
