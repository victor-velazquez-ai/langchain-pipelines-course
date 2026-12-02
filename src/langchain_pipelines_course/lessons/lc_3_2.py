"""lc-3-2 · Cuando el esquema falla."""

from __future__ import annotations

from pathlib import Path

from langchain_pipelines_course.budget import UsageLedger
from langchain_pipelines_course.capture import publish_result
from langchain_pipelines_course.lesson_utils import parser_for, selected_provider
from langchain_pipelines_course.lessons.s03.contracts import extract_with_one_repair
from langchain_pipelines_course.models import chat_model

LESSON_ID = "lc-3-2"
EMAIL_PATH = Path(__file__).with_name("s03") / "data" / "repair_email.txt"


def main() -> None:
    args = parser_for(LESSON_ID).parse_args()
    provider = selected_provider(args)
    email = EMAIL_PATH.read_text(encoding="utf-8")
    ledger = UsageLedger(provider)

    model = chat_model(provider, max_tokens=600)
    result = extract_with_one_repair(model, email, ledger)
    command = (
        "uv run --frozen python -m langchain_pipelines_course.lessons.lc_3_2 "
        f"--provider {provider} --capture"
    )
    publish_result(
        LESSON_ID,
        provider,
        result,
        ledger.as_dict(),
        capture=args.capture,
        command=command,
        input_files=[EMAIL_PATH],
        parameters={"method": "json_schema", "include_raw": True, "max_repairs": 1},
    )
    if not result["final_valid"]:
        raise SystemExit("La única reparación permitida no produjo un objeto válido.")


if __name__ == "__main__":
    main()
