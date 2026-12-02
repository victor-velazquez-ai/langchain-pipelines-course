PROVIDER ?= claude-sub
ID ?= lc-1-1
PYTEST ?= uv run --frozen pytest -q

.PHONY: sync preflight check check-integration check-demo demo capture-all check-s1 check-s2 check-s3 check-s4 check-s5 check-s6 check-s7

sync:
	uv sync --frozen

preflight:
	uv run --frozen python -m langchain_pipelines_course.config --check

check:
	$(PYTEST)

check-integration:
	$(PYTEST) -m integration

demo:
	uv run --frozen python -m langchain_pipelines_course.lessons.$(subst -,_,$(ID)) --provider $(PROVIDER)

capture-all:
	uv run --frozen python scripts/capture_all.py --provider $(PROVIDER)

check-demo:
	uv run --frozen python scripts/check_demo.py $(ID)

check-s1:
	$(PYTEST) tests/s01
check-s2:
	$(PYTEST) tests/s02
check-s3:
	$(PYTEST) tests/s03
check-s4:
	$(PYTEST) tests/s04
check-s5:
	$(PYTEST) tests/s05
check-s6:
	$(PYTEST) tests/s06
check-s7:
	$(PYTEST) tests/s07
