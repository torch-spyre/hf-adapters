# This repository's half of the bench-* targets; the generic ones and the
# BENCH_* plumbing ship with the engine. See `spyre-bench mk`.
# Perf adopts model-layer; quality follows the repository's evals/lm_eval suite.
# Model rows and selections are GENERATED from perf.yaml by bench-generate.
# Every case goes through bench-model-case / bench-eval-case: one path, once.
#   make bench-generate | bench-check-catalog | bench-validate | bench-list | bench-cases
#        bench-check-ids | bench-explain CASE=... | bench-plan | bench-run
#        bench-collect | bench-verdict | bench-smoke | bench-quality
#        bench-perf | bench-decode-trace-run | bench-decode-trace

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

# BENCH_MODE (off|side-by-side|replace) affects bench-perf only.
BENCH_MODE         ?= off
BENCH_PERF_RESULTS ?=

# Given as --perf-dir; `decode_trace` under it is the suite's name, not ours.
BENCH_DECODE_TRACE_PERF_DIR ?= $(BENCH_RESULTS_DIR)/suite
# Where run_benchmark.py --decode-trace put its traces; the step axis here.
BENCH_DECODE_TRACE_DIR ?= $(BENCH_DECODE_TRACE_PERF_DIR)/decode_trace
BENCH_DECODE_TRACE_OUT ?= $(BENCH_RESULTS_DIR)/decode-trace
# The interpreter with spyre-clickhouse-ingest; CI points it at its own venv.
BENCH_DECODE_TRACE_PY ?= python3
# spyre-perf-suite's serializer (feat/decode-trace-step-bundle); absent is fine.
BENCH_DECODE_TRACE_MOD ?= spyre_perf_suite.decode_trace_bundle
# A span tree per step, so this is the whole cost knob for a trace.
BENCH_DECODE_TRACE_STEPS ?= 16
# The cards to trace; BENCH_CARDS is what the pipeline's cell already sets.
BENCH_DECODE_TRACE_CARDS ?= $(or $(BENCH_CARDS),1)
# Empty leaves the trace runner's own default model in place.
BENCH_DECODE_TRACE_MODEL ?=
# PERF_SUITE, not a bare name: this image's suite lives in the project venv.
BENCH_DECODE_TRACE_SUITE ?= $(PERF_SUITE)

# Per-case variables a run.command sets; see the two case targets below.
BENCH_CASE_MODEL   ?=
BENCH_CASE_NAME    ?=
BENCH_CASE_CONFIG  ?=
BENCH_CASE_MODE    ?=
BENCH_SUITE_DIR    ?=
BENCH_RAW_DIR      ?=
BENCH_REPEAT_DIR   ?=
BENCH_EVAL_TASK    ?=
BENCH_EVAL_SETTINGS ?=
BENCH_EVAL_REVISION ?=
BENCH_EVAL_MODEL   ?=
BENCH_EVAL_CONFIG  ?= evals/lm_eval/benchmarks.yaml
BENCH_EVAL_PYTHON  ?= python3

export BENCH_PERF_RESULTS

.PHONY: bench-generate bench-check-catalog bench-check-ids bench-collect bench-quality \
	bench-model-case bench-eval-case bench-perf bench-decode-trace bench-decode-trace-run

bench-generate: ## Regenerate the perf and LM evaluation catalogs from their source lists. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py


bench-check-catalog: ## Fail if benchmarks/ is stale against its perf or LM evaluation inputs. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py --check

# `ids` lists the cases with their stored ids; the engine has no `list` verb.


bench-check-ids: ## Check the identity blocks derive the ids the ingest writes (needs the engine, the ingest, lxml, pyyaml).
	@python3 $(BENCH_DIR)/tools/check_identity_ids.py


bench-collect: ## Gather the ingest input (report XML) of the cases that ran ok into BENCH_RESULTS_DIR/ingest-xml.
	@python3 $(BENCH_DIR)/tools/collect_ingest_xml.py '$(BENCH_RESULTS_DIR)' '$(BENCH_RESULTS_DIR)/ingest-xml'


_quality_pass_env := HF_TOKEN,NLTK_DATA,BENCH_EVAL_PYTHON

# No BENCH_TYPE: the Selection declares types, so a broken selector fails loud.
bench-quality: ## Run quality on Spyre; MODEL_PATH optionally limits the catalog selection.
	@case "$(QUALITY_ARGS)" in '') target=bench-run ;; --dry-run) target=bench-plan ;; \
	  *) echo "bench-quality: only QUALITY_ARGS=--dry-run is supported; edit the quality catalog to change the workload" >&2; exit 2 ;; esac; \
	[ -z "$(QUALITY_RUNNER)$(QUALITY_CONFIG)" ] || { echo "bench-quality uses the runner and config in the spyre-bench catalog" >&2; exit 2; }; \
	selection=model-correctness; cases=; \
	if [ -n "$(strip $(MODEL_PATH))" ]; then \
	  cases="$$(python3 benchmarks/tools/quality_cases.py $(MODEL_PATH))" || exit 2; selection=; \
	fi; \
	$(MAKE) "$$target" BENCH_SELECTION="$$selection" BENCH_CASES="$$cases" BENCH_REQUIRED=1 \
	  BENCH_PASS_ENV='$(or $(BENCH_PASS_ENV),$(_quality_pass_env))'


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


bench-eval-case: ## Launch one configured LM evaluation and expose its measurements to spyre-bench.
	@$(BENCH_EVAL_PYTHON) $(BENCH_DIR)/tools/run_eval_case.py \
		--config '$(BENCH_EVAL_CONFIG)' --benchmark '$(BENCH_EVAL_TASK)' --model '$(BENCH_EVAL_MODEL)' \
		--settings '$(BENCH_EVAL_SETTINGS)' --revision '$(BENCH_EVAL_REVISION)' $(if $(BENCH_EVAL_FROM_RUN),--from-run '$(BENCH_EVAL_FROM_RUN)') \
		--repeat-dir '$(BENCH_REPEAT_DIR)' --raw-dir '$(BENCH_RAW_DIR)'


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


# --help, not `command -v`: PERF_SUITE is uv-wrapped, so the first word is uv.
bench-decode-trace-run: ## Trace a marked prefill+decode run with the perf suite, for bench-decode-trace to fold. Gated on SPYRE_PERF_DECODE_TRACE=1; a no-op without it.
	@if [ "$(SPYRE_PERF_DECODE_TRACE)" != '1' ]; then \
		echo "bench: 'decode-trace-run' skipped: SPYRE_PERF_DECODE_TRACE is not 1"; \
		exit 0; \
	fi; \
	$(BENCH_DECODE_TRACE_SUITE) --help >/dev/null 2>&1 || { \
		echo "bench: 'decode-trace-run' skipped: no spyre-perf-suite in this image. The measured rows are unaffected." >&2; \
		exit 0; \
	}; \
	$(BENCH_DECODE_TRACE_SUITE) --help 2>/dev/null | grep -q -- '--decode-trace' || { \
		echo "WARNING: this spyre-perf-suite has no decode trace; no step rows this run" >&2; \
		exit 0; \
	}; \
	mkdir -p '$(BENCH_DECODE_TRACE_PERF_DIR)'; \
	$(BENCH_DECODE_TRACE_SUITE) --decode-trace \
		--decode-trace-steps '$(BENCH_DECODE_TRACE_STEPS)' \
		$(if $(BENCH_DECODE_TRACE_MODEL),--hf-model '$(BENCH_DECODE_TRACE_MODEL)') \
		$(if $(filter-out 1,$(BENCH_DECODE_TRACE_CARDS)),--ncards '$(BENCH_DECODE_TRACE_CARDS)') \
		--perf-dir '$(BENCH_DECODE_TRACE_PERF_DIR)' || exit $$?; \
	test -d '$(BENCH_DECODE_TRACE_DIR)' || { \
		echo "bench: no $(BENCH_DECODE_TRACE_DIR) after the run." >&2; \
		test ! -d perf/decode_trace || echo "bench: the traces are in perf/decode_trace instead: the suite's --ncards>1 path hardcodes that directory and ignores --perf-dir. Set BENCH_DECODE_TRACE_PERF_DIR=perf, or fix the suite." >&2; \
		exit 0; \
	}


# Not in `tests TEST_TYPE=perf`: --decode-trace exits, dropping the model rows.
bench-decode-trace: ## Turn the suite's decode traces into per-step rows (record_type step_trace, schema 87); BENCH_INGEST=1 records them, needing BENCH_SUBJECT_ID. Run after bench-run.
	@if [ ! -d '$(BENCH_DECODE_TRACE_DIR)' ]; then \
		echo "bench: no $(BENCH_DECODE_TRACE_DIR): the suite ran without SPYRE_PERF_DECODE_TRACE=1, or traced nothing" >&2; \
		exit 0; \
	fi; \
	$(BENCH_DECODE_TRACE_PY) -c 'import spyre_clickhouse_ingest' 2>/dev/null || { \
		echo "bench: 'decode-trace' skipped: $(BENCH_DECODE_TRACE_PY) has no spyre-clickhouse-ingest. Install it from torch-spyre's extensions/clickhouse-ingest, or set BENCH_DECODE_TRACE_PY" >&2; \
		test -n '$(_bench_soft)' || exit 2; exit 0; \
	}; \
	$(BENCH_DECODE_TRACE_PY) -c 'import $(BENCH_DECODE_TRACE_MOD)' 2>/dev/null || { \
		echo "bench: 'decode-trace' skipped: $(BENCH_DECODE_TRACE_PY) has no $(BENCH_DECODE_TRACE_MOD) (spyre-perf-suite feat/decode-trace-step-bundle). The measured rows are unaffected." >&2; \
		exit 0; \
	}; \
	$(BENCH_DECODE_TRACE_PY) -m $(BENCH_DECODE_TRACE_MOD) '$(BENCH_DECODE_TRACE_DIR)' --out '$(BENCH_DECODE_TRACE_OUT)' || exit $$?; \
	test -f '$(BENCH_DECODE_TRACE_OUT)/trace.json' || { \
		echo "bench: $(BENCH_DECODE_TRACE_MOD) wrote no trace.json: nothing to fold" >&2; exit 0; \
	}; \
	rm -rf '$(BENCH_DECODE_TRACE_OUT)/bundle'; \
	$(BENCH_DECODE_TRACE_PY) -m spyre_clickhouse_ingest.trace_bundle '$(BENCH_DECODE_TRACE_OUT)/trace.json' \
		--out '$(BENCH_DECODE_TRACE_OUT)/bundle' \
		--artifact-id '$(or $(BENCH_SUBJECT_ID),00000000-0000-0000-0000-000000000000)' \
		--arch '$(or $(BENCH_ARCH),$(shell uname -m))' || exit $$?; \
	if [ '$(BENCH_INGEST)' != '1' ]; then \
		echo "bench: wrote $(BENCH_DECODE_TRACE_OUT)/bundle/results (BENCH_INGEST=1 to record it in spyre_v2)"; \
		test -n '$(BENCH_SUBJECT_ID)' || echo "bench: its bundle.json names no subject; record the results/ directory through an ingest that supplies one, not this bundle.json" >&2; \
		exit 0; \
	fi; \
	if [ -z '$(BENCH_SUBJECT_ID)' ]; then \
		echo "bench-decode-trace: recording needs BENCH_SUBJECT_ID (the subject artifact)" >&2; \
		exit 2; \
	fi; \
	$(BENCH_DECODE_TRACE_PY) -m spyre_clickhouse_ingest results --from-bundle '$(BENCH_DECODE_TRACE_OUT)/bundle' \
		--trigger-type perf
