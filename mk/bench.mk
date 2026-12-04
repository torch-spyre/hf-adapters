# Thin wrappers over the spyre-bench CLI; BENCH_* variables are the parameters.
# Needs the engine on PATH (BENCH=...); a missing engine or verb exits 2, or 0 if soft.
# CPU pinning is asked for at plan time (BENCH_CPU_*) and applied by the engine.
# BENCH_MODE (off|side-by-side|replace) affects bench-perf only; TEST_TYPE=perf calls it.
# Model rows and selections are GENERATED from perf.yaml by bench-generate.
# Every case goes through bench-model-case / bench-eval-case, so a path is written once.

BENCH              ?= spyre-bench
BENCH_DIR          ?= benchmarks
BENCH_CENTRAL      ?=
BENCH_PACK         ?=
BENCH_PREFIX       ?=
BENCH_BASE_DIR     ?=
BENCH_PURPOSE      ?= on-demand
# From the engine's shared catalog, not redeclared here.
BENCH_ENVIRONMENT  ?= spyre-1card
BENCH_SELECTION    ?=
BENCH_CASES        ?=
BENCH_TIER         ?=
BENCH_TYPE         ?=
BENCH_SUITES       ?=
BENCH_PLAN         ?=
BENCH_SET          ?=
BENCH_REUSE        ?= never
BENCH_INGEST       ?= 0
BENCH_INVOKER      ?= shell
BENCH_ARCH         ?=
BENCH_SUBJECT_ID   ?=
BENCH_RUN_ID       ?=
BENCH_QUIET        ?= $(if $(CI),1,0)
BENCH_PASS_ENV     ?=
BENCH_CPU_PINNING  ?=
BENCH_CPU_SET      ?=
BENCH_PIN_OPTS     ?=
BENCH_REQUIRE_PINNING ?=
BENCH_OUT          ?= results/bench
BENCH_RESULTS_DIR  ?= $(BENCH_OUT)
BENCH_PLAN_FILE    ?= $(BENCH_RESULTS_DIR)/plan/plan.json
BENCH_MODE         ?= off
BENCH_PERF_RESULTS ?=
CASE               ?=
BENCH_OPTIONAL     ?=
BENCH_REQUIRED     ?=
BENCH_ENGINE_REF   ?= main

# Where the vendored question files live; the engine's eval Assets name this, not a path.
BENCH_CHECKOUT_ROOT ?= $(CURDIR)

# Per-case variables a run.command sets; see bench-model-case and bench-eval-case.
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

_bench_env = env BENCH_PURPOSE='$(BENCH_PURPOSE)' BENCH_ENVIRONMENT='$(BENCH_ENVIRONMENT)' BENCH_SELECTION='$(BENCH_SELECTION)' BENCH_CASES='$(BENCH_CASES)' BENCH_TIER='$(BENCH_TIER)' BENCH_TYPE='$(BENCH_TYPE)' BENCH_SUITES='$(BENCH_SUITES)' BENCH_PLAN='$(BENCH_PLAN)' BENCH_SET='$(BENCH_SET)' BENCH_REUSE='$(BENCH_REUSE)' BENCH_INGEST='$(BENCH_INGEST)' BENCH_INVOKER='$(BENCH_INVOKER)' BENCH_ARCH='$(BENCH_ARCH)' BENCH_SUBJECT_ID='$(BENCH_SUBJECT_ID)' BENCH_RUN_ID='$(BENCH_RUN_ID)' BENCH_QUIET='$(BENCH_QUIET)' BENCH_PASS_ENV='$(_bench_pass)' BENCH_PERF_RESULTS='$(BENCH_PERF_RESULTS)' BENCH_PACK='$(BENCH_PACK)' BENCH_CPU_PINNING='$(BENCH_CPU_PINNING)' BENCH_CPU_SET='$(BENCH_CPU_SET)' BENCH_PIN_OPTS='$(BENCH_PIN_OPTS)' BENCH_REQUIRE_PINNING='$(BENCH_REQUIRE_PINNING)' BENCH_CHECKOUT_ROOT='$(BENCH_CHECKOUT_ROOT)'
_comma := ,
_bench_pass = $(BENCH_PASS_ENV)$(if $(BENCH_PERF_RESULTS),$(if $(BENCH_PASS_ENV),$(_comma))BENCH_PERF_RESULTS)
_bench_install = uv pip install 'spyre-bench[ingest] @ git+https://github.com/torch-spyre/torch-spyre@$(BENCH_ENGINE_REF)\#subdirectory=extensions/spyre-bench'

# The shared catalog and a leg's BENCH_CENTRAL compose; dropping either dangles refs.
BENCH_SHARED_CATALOG ?= $(shell $(BENCH) catalogs --path llm 2>/dev/null)
_bench_central = $(if $(BENCH_SHARED_CATALOG), --central '$(BENCH_SHARED_CATALOG)')$(if $(BENCH_CENTRAL), --central '$(BENCH_CENTRAL)')
_bench_cat = --catalog '$(BENCH_DIR)'$(_bench_central)

# With neither set, say the real cause once instead of one dangling error per case.
_bench_no_central = \
	echo "bench: no shared catalog, so every Environment reference would dangle." >&2; \
	echo "       '$(BENCH) catalogs --path llm' returned nothing: the installed engine predates" >&2; \
	echo "       spyre_bench/catalogs/. Install an engine that ships it:" >&2; \
	echo "         $(_bench_install)" >&2; \
	echo "       or pass BENCH_CENTRAL=<dir> holding the shared resources." >&2
# $(call _bench_do,VERB,CMD): run CMD if the verb and catalog resolve, else fail or skip.
_bench_soft = $(if $(BENCH_REQUIRED),,$(BENCH_OPTIONAL))
_bench_do = if ! command -v $(firstword $(BENCH)) >/dev/null 2>&1 || ! $(BENCH) --help 2>&1 | grep -q '^  $(1) '; then echo "bench: '$(BENCH)' with a '$(1)' verb is not available. Install spyre-bench (and the ingest, from a torch-spyre checkout): $(_bench_install)" >&2; if [ "$(_bench_soft)" = 1 ]; then echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; exit 0; fi; exit 2; elif [ -z "$(strip $(BENCH_SHARED_CATALOG))" ] && [ -z "$(strip $(BENCH_CENTRAL))" ]; then $(_bench_no_central); if [ "$(_bench_soft)" = 1 ]; then echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; exit 0; fi; exit 2; else $(2); fi
_bench_plan_cmd = $(_bench_env) $(BENCH) plan $(_bench_cat) --out '$(BENCH_PLAN_FILE)'

.PHONY: bench-validate bench-list bench-explain bench-plan bench-run bench-verdict bench-check-ids bench-collect bench-smoke bench-perf bench-quality \
	bench-generate bench-check-catalog bench-model-case bench-eval-case


bench-validate: ## Validate benchmark definitions (no hardware, no network); BENCH_BASE_DIR=<dir> reports series changes.
	@$(call _bench_do,validate,$(_bench_env) $(BENCH) validate '$(BENCH_DIR)'$(_bench_central)$(if $(BENCH_BASE_DIR), --base-dir '$(BENCH_BASE_DIR)'))

bench-check-ids: ## Check the identity blocks derive the ids the ingest writes (needs the engine, the ingest, lxml, pyyaml).
	@python3 $(BENCH_DIR)/tools/check_identity_ids.py

bench-generate: ## Regenerate the model rows in project.yaml and selections.yaml from tests/model_lists/perf.yaml. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py

bench-check-catalog: ## Fail if benchmarks/ is stale against tests/model_lists/perf.yaml. Hardware-free, no engine.
	@python3 scripts/generate_bench_definitions.py --check

# `ids` is the verb that lists the cases with their stored ids; the engine has no `list`.
bench-list: ## List benchmark cases with the stored id of each.
	@$(call _bench_do,ids,$(_bench_env) $(BENCH) ids $(_bench_cat))

bench-explain: ## Show one case with every reference resolved and its ids (CASE=<case name>).
	@test -n "$(CASE)" || { echo "CASE=<case name> is required" >&2; exit 2; }
	@$(call _bench_do,explain,$(_bench_env) $(BENCH) explain '$(CASE)' $(_bench_cat)$(if $(BENCH_ENVIRONMENT), --environment '$(BENCH_ENVIRONMENT)'))

bench-plan: ## Write BENCH_PLAN_FILE (default BENCH_RESULTS_DIR/plan/plan.json) for the selected cases; runs nothing.
	@$(call _bench_do,plan,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd))

bench-run: ## Plan (unless BENCH_PLAN=<plan.json>), then run on this machine's devices; writes BENCH_RESULTS_DIR.
	@$(call _bench_do,run,$(if $(BENCH_PLAN),:,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd)) && mkdir -p '$(BENCH_RESULTS_DIR)' && $(BENCH_PREFIX) $(_bench_env) $(BENCH) run $(_bench_cat) --plan '$(or $(BENCH_PLAN),$(BENCH_PLAN_FILE))' --out '$(BENCH_RESULTS_DIR)')

bench-collect: ## Gather the ingest input (report XML) of the cases that ran ok into BENCH_RESULTS_DIR/ingest-xml.
	@python3 $(BENCH_DIR)/tools/collect_ingest_xml.py '$(BENCH_RESULTS_DIR)' '$(BENCH_RESULTS_DIR)/ingest-xml'

bench-verdict: ## Verdict words for the run (BENCH_RUN_ID, else run.json stored_run_ids); fails when no stored id is known or no rows exist.
	@$(call _bench_do,verdict,id='$(BENCH_RUN_ID)'; [ -n "$$id" ] || id=$$(python3 $(BENCH_DIR)/tools/stored_run_id.py '$(BENCH_RESULTS_DIR)') || exit 2; $(BENCH) verdict --run-id "$$id" --json > '$(BENCH_RESULTS_DIR)/verdict.json' && python3 $(BENCH_DIR)/tools/stored_run_id.py --check-verdict '$(BENCH_RESULTS_DIR)/verdict.json')

# No BENCH_TYPE: the Selection declares types itself, so a broken selector fails loudly.
bench-quality: ## Score the evals/ question samples on the device as quality results (Selection model-correctness).
	@$(MAKE) bench-run BENCH_SELECTION=model-correctness BENCH_CASES=

bench-smoke: ## Run the `smoke` selection once, as an on-demand check of the harness.
	@$(MAKE) bench-run BENCH_SELECTION=smoke BENCH_CASES= BENCH_PURPOSE=on-demand BENCH_SET=run.repeats=1 BENCH_INGEST=0

# No bench-report: no such verb; see BENCH_RESULTS_DIR/run.json and bench-verdict.

# The only places a runner's path is written down; the engine calls these per case.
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

# What TEST_TYPE=perf calls: advisory side-by-side, authoritative in replace mode.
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
