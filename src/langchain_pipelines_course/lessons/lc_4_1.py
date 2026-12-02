"""lc-4-1 · De archivo a Document."""

from __future__ import annotations

from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for
from langchain_pipelines_course.lessons.s04.retrieval import POLICY_DIR, load_policies

LESSON_ID = "lc-4-1"


def main() -> None:
    args = parser_for(LESSON_ID, provider=False).parse_args()
    documents = load_policies()
    result = {
        "document_count": len(documents),
        "documents": [
            {
                "document_id": doc.id,
                "source": doc.metadata["source"],
                "policy_id": doc.metadata["policy_id"],
                "revision": doc.metadata["revision"],
                "sha256": doc.metadata["sha256"],
                "character_count": doc.metadata["character_count"],
            }
            for doc in documents
        ],
    }
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_4_1 --capture"
    )
    publish_result(
        LESSON_ID,
        "no-model",
        result,
        {"provider": "no-model", "call_count": 0, "cost_usd": 0.0},
        capture=args.capture,
        command=command,
        input_files=sorted(POLICY_DIR.glob("*.md")),
        parameters={"loader": "pathlib.Path.read_text", "encoding": "utf-8"},
    )


if __name__ == "__main__":
    main()
