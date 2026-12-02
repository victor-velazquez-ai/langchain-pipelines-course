"""lc-4-2 · Chunks que conservan origen."""

from __future__ import annotations

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for
from langchain_pipelines_course.lessons.s04.retrieval import (
    POLICY_DIR,
    chunk_records,
    load_policies,
    split_policies,
)

LESSON_ID = "lc-4-2"
CONFIGURATIONS = ((360, 60), (220, 40))


def main() -> None:
    args = parser_for(LESSON_ID, provider=False).parse_args()
    documents = load_policies({"POL-DAMAGE", "POL-DELAY"})
    comparisons = []
    for chunk_size, overlap in CONFIGURATIONS:
        chunks = split_policies(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        comparisons.append(
            {
                "settings": {"chunk_size": chunk_size, "chunk_overlap": overlap},
                "chunk_count": len(chunks),
                "chunks": chunk_records(chunks),
            }
        )
    result = {
        "policy_ids": [doc.metadata["policy_id"] for doc in documents],
        "configurations": comparisons,
        "metadata_preserved": all(
            "source" in chunk
            for comparison in comparisons
            for chunk in comparison["chunks"]
        ),
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_4_2 --capture"
    )
    publish_result(
        LESSON_ID,
        "no-model",
        result,
        {"provider": "no-model", "call_count": 0, "cost_usd": 0.0},
        capture=args.capture,
        command=command,
        input_files=[POLICY_DIR / "POL-DAMAGE.md", POLICY_DIR / "POL-DELAY.md"],
        parameters={"configurations": CONFIGURATIONS, "add_start_index": True},
    )


if __name__ == "__main__":
    main()
