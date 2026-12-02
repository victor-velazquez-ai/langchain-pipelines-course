"""Comprueba que un módulo de demo existe y expone un punto de entrada."""

from __future__ import annotations

import importlib
import re
import sys


def main() -> None:
    if len(sys.argv) != 2 or not re.fullmatch(r"lc-[1-7]-[1-5]", sys.argv[1]):
        raise SystemExit("Uso: python scripts/check_demo.py lc-X-Y")
    module_name = sys.argv[1].replace("-", "_")
    module = importlib.import_module(f"langchain_pipelines_course.lessons.{module_name}")
    if not callable(getattr(module, "main", None)):
        raise SystemExit(f"{module.__name__} debe definir main().")
    print(f"OK: {module.__name__}")
