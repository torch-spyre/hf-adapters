# This repository's half of the bench-* targets; the generic ones and the
# BENCH_* plumbing ship with the engine. See `spyre-bench mk`.
# The Benchmarks ship with it too: benchmarks/ adopts bundles, declaring none.
# Model rows and selections are GENERATED from perf.yaml by bench-generate.
# Every case goes through bench-model-case / bench-eval-case: one path, once.
#   make bench-generate | bench-check-catalog | bench-validate | bench-list | bench-cases
#        bench-check-ids | bench-explain CASE=... | bench-plan | bench-run
#        bench-collect | bench-verdict | bench-smoke | bench-quality
#        bench-perf

# Defaults we differ on; set before the include, which uses ?= throughout.
BENCH_ENVIRONMENT  ?= spyre-1card
BENCH_OUT          ?= results/bench
BENCH_RESULTS_DIR  ?= $(BENCH_OUT)
BENCH_PLAN_FILE    ?= $(BENCH_RESULTS_DIR)/plan/plan.json

# BENCH_MK, not BENCH: a target may swap BENCH for a stub that has no `mk` verb.
BENCH_MK ?= spyre-bench
_bench_fragment := $(shell $(BENCH_MK) mk --path 2>/dev/null)
-include $(_bench_fragment)

# BENCH_MK, not BENCH: a target may swap BENCH for a stub with no `mk` verb.
# Without the engine the fragment is absent, so the generic targets would not
# exist and `make bench-validate` would die. Keep the graceful skip.
ifeq ($(_bench_fragment),)
bench-validate bench-list bench-cases bench-explain bench-plan bench-run bench-verdict bench-smoke:
	@echo "bench: '$@' needs spyre-bench, which is not installed." >&2; \
	if [ -n "$(BENCH_REQUIRED)" ] || [ -z "$(BENCH_OPTIONAL)" ]; then \
		echo "bench: set BENCH_OPTIONAL=1 to skip instead of failing" >&2; exit 2; \
	else echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; fi
endif

# Where the vendored question files live; the eval Assets name this, not a path.
BENCH_CHECKOUT_ROOT ?= $(CURDIR)
# BENCH_MODE (off|side-by-side|replace) affects bench-perf only.
BENCH_MODE         ?= off
BENCH_PERF_RESULTS ?=

# Per-case variables a run.command sets; see the two case targets below.
BENCH_CASE_MODEL   ?=
BENCH_CASE_NAME    ?=
BENCH_CASE_CONFIG  ?=
BENCH_CASE_MODE    ?=
BENCH_SUITE_DIR    ?=
BENCH_RAW_DIR      ?=
BENCH_REPEAT_DIR   ?=
BENCH_EVAL_TASK    ?=
BENCH_EVAL_MODEL   ?=
BENCH_EVAL_LIMIT   ?=

export BENCH_CHECKOUT_ROOT BENCH_PERF_RESULTS

.PHONY: bench-generate bench-check-catalog bench-check-ids bench-collect bench-quality \
	bench-model-case bench-eval-case bench-perf

bench-generate: ## Regenerate the model rows in project.yaml and selections.yaml from tests/model_lists/perf.yaml. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py


bench-check-catalog: ## Fail if benchmarks/ is stale against tests/model_lists/perf.yaml. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py --check

# `ids` lists the cases with their stored ids; the engine has no `list` verb.


bench-check-ids: ## Check the identity blocks derive the ids the ingest writes (needs the engine, the ingest, lxml, pyyaml).
	@python3 $(BENCH_DIR)/tools/check_identity_ids.py


bench-collect: ## Gather the ingest input (report XML) of the cases that ran ok into BENCH_RESULTS_DIR/ingest-xml.
	@python3 $(BENCH_DIR)/tools/collect_ingest_xml.py '$(BENCH_RESULTS_DIR)' '$(BENCH_RESULTS_DIR)/ingest-xml'


# No BENCH_TYPE: the Selection declares types, so a broken selector fails loud.
bench-quality: ## Score the evals/ question samples on the device as quality results (Selection model-correctness).
	@$(MAKE) bench-run BENCH_SELECTION=model-correctness BENCH_CASES=


# The only places a runner's path is written; the engine calls these per case.
bench-model-case: ## Run one models perf case (used by the adopted bundle's run.command).
	@test -n "$(BENCH_CASE_NAME)" || { echo "usage: make bench-model-case BENCH_CASE_MODEL=... BENCH_CASE_NAME=... BENCH_CASE_CONFIG=... BENCH_CASE_MODE=... BENCH_SUITE_DIR=... BENCH_RAW_DIR=..." >&2; exit 2; }
	@python3 $(BENCH_DIR)/tools/run_model_case.py \
		--model '$(BENCH_CASE_MODEL)' \
		--name '$(BENCH_CASE_NAME)' \
		--config '$(BENCH_CASE_CONFIG)' \
		--mode '$(BENCH_CASE_MODE)' \
		--suite-dir '$(BENCH_SUITE_DIR)' \
		--raw-dir '$(BENCH_RAW_DIR)' \
		$(if $(BENCH_REPEAT_DIR),--repeat-dir '$(BENCH_REPEAT_DIR)')


bench-eval-case: ## Score one evals/ question set (used by a model-correctness case's run.command).
	@test -n "$(BENCH_EVAL_TASK)" || { echo "usage: make bench-eval-case BENCH_EVAL_TASK=gsm8k|mmlu CASE=... BENCH_EVAL_MODEL=... BENCH_EVAL_LIMIT=... BENCH_REPEAT_DIR=... BENCH_RAW_DIR=..." >&2; exit 2; }
	@python3 $(BENCH_DIR)/tools/run_eval_case.py \
		--task '$(BENCH_EVAL_TASK)' \
		--case '$(CASE)' \
		--model '$(BENCH_EVAL_MODEL)' \
		--limit '$(BENCH_EVAL_LIMIT)' \
		--repeat-dir '$(BENCH_REPEAT_DIR)' \
		--raw-dir '$(BENCH_RAW_DIR)'


# What TEST_TYPE=perf calls: advisory side-by-side, authoritative in replace.
# Reads the legacy reports in RESULTS_DIR, so nothing is measured twice.
bench-perf: ## BENCH_MODE=side-by-side|replace: run MODEL_PATH's cases through the engine; off does nothing.
	@case "$(BENCH_MODE)" in \
	  off|"") exit 0 ;; \
	  side-by-side|replace) ;; \
	  *) echo "ERROR: BENCH_MODE must be off, side-by-side or replace (got '$(BENCH_MODE)')" >&2; exit 2 ;; \
	esac; \
	[ "$(RESULTS_DIR)" != . ] || { echo "ERROR: bench-perf needs RESULTS_DIR (the directory perf-tests wrote)" >&2; exit 2; }; \
	models="$$($(PYTHON) -c "import sys; sys.path.insert(0, 'tests'); import model_registry as mr; print(' '.join(mr._exclude(sys.argv[1:])))" $(MODEL_PATH))" || { echo "bench: could not apply tests/model_lists/exclude.yaml" >&2; exit 1; }; \
	cases="$$($(PYTHON) scripts/bench_model_cases.py $$models)" || { echo "bench: could not list the cases of $$models" >&2; exit 1; }; \
	[ -n "$$cases" ] || { echo "bench: no declared case for $(MODEL_PATH)" >&2; [ "$(BENCH_MODE)" = side-by-side ]; exit $$?; }; \
	$(MAKE) bench-run BENCH_CASES="$$cases" BENCH_SELECTION= BENCH_INGEST=0 \
	  BENCH_RESULTS_DIR='$(abspath $(RESULTS_DIR))-bench' $(if $(filter side-by-side,$(BENCH_MODE)),BENCH_PERF_RESULTS='$(abspath $(RESULTS_DIR))')
