from __future__ import annotations

import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessageChunk

from langchain_pipelines_course.lessons.lc_1_2 import (
    prompt_with_examples,
    prompt_without_examples,
    serialize_messages,
)
from langchain_pipelines_course.lessons.lc_1_3 import combine_chunks
from tests.fakes import fake_chat


ROOT = Path(__file__).resolve().parents[2]


def load_solution():
    path = ROOT / "exercises" / "s01" / "solution.py"
    spec = importlib.util.spec_from_file_location("exercise_s01_solution", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prompt_examples_are_real_messages() -> None:
    plain = prompt_without_examples().invoke({"ticket": "daño"}).to_messages()
    few_shot = prompt_with_examples().invoke({"ticket": "daño"}).to_messages()
    assert len(plain) == 2
    assert len(few_shot) == 6
    assert [row["type"] for row in serialize_messages(few_shot)] == [
        "system", "human", "ai", "human", "ai", "human"
    ]


def test_stream_chunks_join_without_rewriting() -> None:
    combined = combine_chunks([AIMessageChunk(content="re"), AIMessageChunk(content="traso")])
    assert combined.content == "retraso"


def test_exercise_cache_avoids_duplicate_call() -> None:
    solution = load_solution()
    model = fake_chat("alta", "media")
    classifier = solution.CachedPriorityClassifier(model)
    assert classifier.classify("retraso crítico") == "alta"
    assert classifier.classify("retraso crítico") == "alta"
    assert classifier.classify("consulta normal") == "media"
    assert model.call_count == 2


def test_exercise_rejects_invalid_priority() -> None:
    solution = load_solution()
    classifier = solution.CachedPriorityClassifier(fake_chat("urgente"))
    try:
        classifier.classify("ticket")
    except ValueError as error:
        assert "inválida" in str(error)
    else:
        raise AssertionError("Una prioridad fuera del contrato debe fallar.")
