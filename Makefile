SHELL := /bin/bash
.DEFAULT_GOAL := help

# TEST_TYPE selects which subset of tests to run (uniform knob across the
# product repos: torch-spyre, hf-adapters, spyre-inference). These tier names
# are literal, first-class values -- there is no alias-resolution layer:
#   unit        — all spyre-native tests (excludes the heavy upstream suites)
#   integration — token_compare and vlm, using their lists in integration.yaml, plus
#                 model_components in CI. Use token_compare by itself via its Make
#                 target, or in a multi-suite combo (e.g. TEST_TYPE="token_compare load").
#   regression  — standard Spyre suites without lm-eval quality benchmarks
#   trunk       — same coverage as regression; push-to-main CI label (see
#                 resolve_test_type.sh)
#   perf        — spyre-perf-suite's MODEL benchmarks (--hf-only), one run per model in tests/model_lists/perf.yaml (perf-tests).
#                 The op/kernel half of that suite is measured in torch-spyre instead
#                 (--ops-only there), so each image measures the layer it owns
#                 and the op suite is not run twice. Models live here because
#                 they need hf-adapters' exact transformers pin, which only this
#                 image carries. -dev only: -minimal has no perf wheel.
#   quality     — lm-eval benchmarks only, using evals/lm_eval/models.yaml unless MODEL_PATH is set.
# Also accepts a space-separated list of individual suite keys (matches
# _test_matrix.yaml's `test_type` semantics), e.g. TEST_TYPE="smoke load".
# Empty / unset defaults to "regression".
TEST_TYPE ?= regression

# MODEL_KEY selects tests with a pytest -k expression
# (local dev use, e.g. `make tests MODEL_KEY=granite` to match several paths
# at once); empty = run every model in the suite.
MODEL_KEY ?=

# MODEL_PATH narrows a suite to a specific set of models via pytest's --model-path
# (see tests/conftest.py's pytest_generate_tests), which replaces the
# registry-derived parametrization outright rather than filtering it -- so it
# works for any model path, including ones that lost the smallest-per-adapter
# CAUSAL_PATHS/EMBED_PATHS/VISION_PATHS representative slot. Space-separated for
# multiple models in one invocation. Matrix-style per-model CI jobs pass a
# single path (see _test_matrix.yaml). An explicit MODEL_PATH always wins;
# left empty, the `tests` target below falls back to tests/model_lists/<tier>.yaml
# for tiers that have one (e.g. integration) -- no model names are hardcoded
# in this file itself, only the tier -> file lookup mechanism.
MODEL_PATH ?=

# Flags passed verbatim to pytest, mirroring _test_matrix.yaml's extra_test_flags.
PYTEST_ARGS ?= -s -vvv

# Pytest invocation. Override e.g. `make adapter-coverage-tests PYTEST="python -m pytest"`
# for callers without a uv-managed venv (the adapter-coverage job runs on a bare
# ubuntu-latest runner with only `pip install pytest`, no uv/project venv).
# --active --no-sync targets the prebaked image venv ($VIRTUAL_ENV) and skips
# re-resolution: the lockfile pins torch to a +cpu build that has no ppc64le wheel,
# so any resolve fails there even though the venv already has a local torch build.
PYTEST ?= uv run --active --no-sync pytest

# Suffix for a suite target whose selection can legitimately come out empty: pytest exits 5
# when it collects nothing (every case skipped at collection on this arch, or a -k/--model-path
# matching none), which is an empty selection and not a failure. It has to be absorbed in the
# suite target itself -- a recursive make flattens every recipe failure to its own exit 2, so
# the `tests` dispatcher cannot tell a 5 from a 1. Every other status propagates unchanged.
OK_IF_NO_TESTS = || { rc=$$?; if [ $$rc -eq 5 ]; then echo "WARNING: $@: no tests collected (empty selection) -- not treated as a failure" >&2; else exit $$rc; fi; }

# Python invocation for target scripts and inline helper invocations; same --active --no-sync reasoning.
PYTHON ?= uv run --active --no-sync python3

# Benchmark invocation for perf-tests; same --active --no-sync reasoning as PYTEST above.
PERF_SUITE ?= uv run --active --no-sync spyre-perf-suite

# When set, write JUnit XML here. Unset = no JUnit file (plain local run).
JUNIT_XML ?=

# Root all suite targets' JUnit output under one directory so a caller can glob
# it in one shot (ingest_xml.py globs non-recursively).
RESULTS_DIR ?= .

# Benchmark-definition wrappers (bench-validate, bench-plan, bench-run, ...); see benchmarks/README.md.
include mk/bench.mk

ifneq ($(MODEL_KEY),)
K_ARGS := -k "$(MODEL_KEY)"
else
K_ARGS :=
endif

ifneq ($(strip $(MODEL_PATH)),)
MODEL_PATH_ARGS := $(foreach model,$(MODEL_PATH),--model-path "$(model)")
else
MODEL_PATH_ARGS :=
endif

.PHONY: help test tests model-support-tests adapter-coverage-tests smoke-tests multibatch-tests load-tests direct-load-tests \
        token-compare-tests embed-compare-tests sentence_transformers_multimodal_tests vlm-tests reranker-tests model-module-tests \
        masked-lm-compare-tests question-answering-compare-tests seq-classification-compare-tests image-classification-compare-tests object-detection-compare-tests \
        token-classification-compare-tests time-series-compare-tests structured-decision-compare-tests decision-compare-tests yolo-compare-tests model-components-tests edge-cases-tests perf-tests

help: ## Show this help message
	@awk 'BEGIN {FS = ":.*?## "} /^[0-9a-zA-Z_-]+:.*?## / {printf "\033[36m%-24s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Variables: TEST_TYPE=unit|integration|regression|trunk|perf|quality|<space-separated suite keys, e.g. smoke sentence_transformers_multimodal edge_cases model_support> (default regression),"
	@echo "  MODEL_KEY (pytest -k filter, default all), MODEL_PATH (exact model path via --model-path, overrides registry parametrization),"
	@echo "  PERF_SCHEDULE=nightly|weekly (TEST_TYPE=perf: which perf.yaml section to run, default nightly), PERF_REPORT=split|combined (default '$(PERF_REPORT)'),"
	@echo "  QUALITY_ARGS=--dry-run plans the selected quality cases without running inference,"
	@echo "  EDGE_CASE_FILE=<file>.py (edge_cases: one file), MODULE_CONFIG=<file>.yaml (model_module: one config), MODULE_TEST_FILTER (model_module: pytest -k),"
	@echo "  MODEL_SUPPORT_TOP_K (default $(MODEL_SUPPORT_TOP_K)), MODEL_SUPPORT_MAX_PARAMS (default $(MODEL_SUPPORT_MAX_PARAMS)),"
	@echo "  PYTEST_ARGS (default '$(PYTEST_ARGS)'), JUNIT_XML (single-suite targets only), RESULTS_DIR (default '$(RESULTS_DIR)')"

# Suite keys, one target each -- same vocabulary and test_types membership as
# _test_matrix.yaml. Each is independently runnable with its own JUNIT_XML.
adapter-coverage-tests: ## Run adapter registry coverage, build-action, and Hub fixture checks (suite key: adapter_coverage)
	$(PYTEST) -v --noconftest tests/test_adapter_coverage.py tests/test_perf_coverage.py tests/test_build_hf_adapters.py tests/test_cache_config_fixtures.py tests/test_manage_cache_errors.py $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML))

direct-load-tests: ## Run direct-to-device load tests: staged-vs-direct compare and host memory (needs MODEL_PATH)
	$(PYTEST) $(PYTEST_ARGS) tests/spyre/test_direct_load_compare_spyre.py tests/spyre/test_direct_load_memory_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML))

smoke-tests: ## Run e2e smoke tests (suite key: smoke)
	$(PYTEST) $(PYTEST_ARGS) --suite smoke tests/spyre/test_e2e_smoke_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

multibatch-tests: ## Compare batched and single-prompt Spyre inference (suite key: multibatch)
	$(PYTEST) $(PYTEST_ARGS) --suite multibatch tests/spyre/test_e2e_multibatch_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

load-tests: ## Run load tests (suite key: load)
	# test_load_spyre.py is the one suite file with FOUR model_path-parametrized
	# functions (causal/embed/masked-LM/QA) sharing that fixture name. conftest's
	# --model-path override reparametrizes every function with a model_path
	# fixture, not just the one whose registry the model belongs to -- so it
	# would force the other three to load the model through the wrong auto-class
	# and fail. Filter via -k (substring on the test ID) instead, which only
	# selects the one matching parametrization, same as every other suite target
	# gets from --model-path (safe here because MODEL_PATH is always one exact
	# registry path, never an attacker-controlled or ambiguous substring).
	@if [ -n "$(strip $(MODEL_PATH))" ]; then \
	  models="$$($(PYTHON) -c "import sys; sys.path.insert(0, 'tests'); import model_registry as mr; print(' '.join(mr.resolve_load_test_models(sys.argv[1:])[0]))" $(MODEL_PATH))"; \
	  invalid="$$($(PYTHON) -c "import sys; sys.path.insert(0, 'tests'); import model_registry as mr; print(' '.join(mr.resolve_load_test_models(sys.argv[1:])[1]))" $(MODEL_PATH))"; \
	  if [ -n "$$invalid" ]; then \
	    echo "ERROR: Invalid model path(s) for load tests: $$invalid" >&2; \
	    exit 1; \
	  fi; \
	  if [ -z "$$models" ]; then \
	    echo "All requested models in MODEL_PATH are excluded on $$(uname -m) (see tests/model_lists/exclude.yaml); skipping load-tests."; \
	    if [ -n "$(JUNIT_XML)" ]; then \
	      mkdir -p "$$(dirname "$(JUNIT_XML)")" && \
	      echo '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="load" errors="0" failures="0" skipped="1" tests="1"><testcase classname="tests.spyre.test_load_spyre" name="skipped_excluded_models"><skipped message="Excluded on this architecture"/></testcase></testsuite></testsuites>' > "$(JUNIT_XML)"; \
	    fi; \
	    exit 0; \
	  fi; \
	  k_expr="$$(echo "$$models" | sed -E 's/[[:space:]]+/ or /g')"; \
	  $(PYTEST) $(PYTEST_ARGS) --suite load tests/spyre/test_load_spyre.py -k "$$k_expr" $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS); \
	else \
	  $(PYTEST) $(PYTEST_ARGS) --suite load tests/spyre/test_load_spyre.py $(K_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS); \
	fi

TOKEN_COMPARE_TEST := tests/spyre/test_e2e_token_compare_spyre.py
VLM_TEST := tests/spyre/test_vlm_e2e_spyre.py

token-compare-tests: ## Run token-compare tests (suite key: token_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite token_compare $(TOKEN_COMPARE_TEST) $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

model-components-tests: ## Run model component tests (suite key: model_components)
	$(PYTEST) $(PYTEST_ARGS) --suite model_components tests/spyre/test_model_components_spyre.py tests/spyre/test_qwen_hybrid_spyre.py tests/spyre/test_swa_layer_ab_spyre.py tests/spyre/test_moe_prefill_work_division_spyre.py tests/spyre/test_granite_compact_prefill_spyre.py $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

embed-compare-tests: ## Run embed-compare tests (suite key: embed_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite embed_compare tests/spyre/test_e2e_embed_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

sentence_transformers_multimodal_tests: ## Run SentenceTransformers multimodal integration (suite key: sentence_transformers_multimodal)
	$(PYTEST) $(PYTEST_ARGS) --suite sentence_transformers_multimodal tests/spyre/test_sentence_transformers_multimodal_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

vlm-tests: ## Run VLM e2e tests (suite key: vlm)
	$(PYTEST) $(PYTEST_ARGS) --suite vlm $(VLM_TEST) $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

reranker-tests: ## Run reranker compare tests (suite key: reranker_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite reranker_compare tests/spyre/test_e2e_reranker_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

masked-lm-compare-tests: ## Run masked-LM compare tests (suite key: masked_lm_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite masked_lm_compare tests/spyre/test_e2e_masked_lm_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

question-answering-compare-tests: ## Run question-answering compare tests (suite key: question_answering_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite question_answering_compare tests/spyre/test_e2e_question_answering_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

seq-classification-compare-tests: ## Run seq-classification compare tests (suite key: seq_classification_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite seq_classification_compare tests/spyre/test_e2e_seq_classification_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

image-classification-compare-tests: ## Compare Spyre image classifiers against stock HF on CPU (suite key: image_classification_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite image_classification_compare tests/spyre/test_e2e_image_classification_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

object-detection-compare-tests: ## Compare Spyre object detectors against the reference on CPU (suite key: object_detection_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite object_detection_compare tests/spyre/test_e2e_object_detection_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

token-classification-compare-tests: ## Run token-classification compare tests (suite key: token_classification_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite token_classification_compare tests/spyre/test_e2e_token_classification_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

time-series-compare-tests: ## Run time series forecast comparison tests (suite key: time_series_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite time_series_compare tests/spyre/test_e2e_time_series_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML))

ctc-compare-tests: ## Run CTC speech-recognition compare tests (suite key: ctc_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite ctc_compare tests/spyre/test_e2e_ctc_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

transducer-compare-tests: ## Run RNN-T/TDT speech-recognition compare tests (suite key: transducer_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite transducer_compare tests/spyre/test_e2e_transducer_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

structured-decision-compare-tests: ## Run structured-decision compare tests (suite key: structured_decision_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite structured_decision_compare tests/spyre/test_e2e_structured_decision_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

decision-compare-tests: ## Run Transformers decision-model compare tests (suite key: decision_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite decision_compare tests/spyre/test_e2e_decision_compare_spyre.py $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

# Ultralytics YOLO CPU-vs-Spyre detection/segmentation compare. Not a transformers model, so
# it has no model registry entry and no --model-path axis; MODEL_KEY (-k) picks a checkpoint
# in brackets for an exact test id (MODEL_KEY="[yolo26n]"; a bare yolo26n also matches
# yolo26n-seg), which is how the CI matrix runs one leg per model.
yolo-compare-tests: ## Run Ultralytics YOLO compare tests (suite key: yolo_compare)
	$(PYTEST) $(PYTEST_ARGS) --suite yolo_compare tests/spyre/test_e2e_yolo_compare_spyre.py $(K_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

# EDGE_CASE_FILE narrows edge-cases-tests to one file under tests/spyre/edge_cases/
# (matrix-style per-file CI jobs pass this); empty = run every file in the directory.
# All edge-case tests are @pytest.mark.slow, so --run-slow is passed unconditionally.
EDGE_CASE_FILE ?=
edge-cases-tests: ## Run edge-case tests (suite key: edge_cases; EDGE_CASE_FILE=<file>.py narrows to one)
	$(PYTEST) $(PYTEST_ARGS) --suite edge_cases --run-slow $(if $(EDGE_CASE_FILE),tests/spyre/edge_cases/$(EDGE_CASE_FILE),tests/spyre/edge_cases/) $(K_ARGS) $(MODEL_PATH_ARGS) $(if $(JUNIT_XML),--junitxml=$(JUNIT_XML)) $(OK_IF_NO_TESTS)

# PERF_SCHEDULE selects which section of tests/model_lists/perf.yaml the `tests`
# target reads models from when TEST_TYPE=perf: `nightly` (the small hand-picked
# large-model set) or `weekly` (the registry entries marked `weekly_perf`,
# exposed through WEEKLY_PERF_PATHS). Only consulted for the perf tier -- other
# tiers' lists are flat (no sections). An explicit MODEL_PATH still overrides it.
PERF_SCHEDULE ?= nightly

# split: per-model file names, so parallel GHA legs never collide in ingest's workflow/run_id/<basename> dedup key.
# combined: one shared perf dir, so the last run's report.xml covers every model (Jenkins product-test's require_results_file).
PERF_REPORT ?= split
# Expose only this checkout's hf_adapters: the repo root's top-level utils/ would shadow spyre-perf-suite's utils package.
perf-tests: ## Run spyre-perf-suite once per MODEL_PATH model into RESULTS_DIR (suite key: perf; PERF_REPORT=split|combined)
	@if [[ -z "$(strip $(MODEL_PATH))" ]]; then echo "ERROR: perf-tests needs MODEL_PATH (see tests/model_lists/perf.yaml)" >&2; exit 1; fi; \
	if [[ "$(PERF_REPORT)" != split && "$(PERF_REPORT)" != combined ]]; then echo "ERROR: PERF_REPORT must be split or combined" >&2; exit 1; fi; \
	results="$$(mkdir -p "$(RESULTS_DIR)" && cd "$(RESULTS_DIR)" && pwd)"; \
	shim="$$results/.hf-adapters-path"; mkdir -p "$$shim" && ln -sfn "$$PWD/hf_adapters" "$$shim/hf_adapters"; \
	models="$$($(PYTHON) -c "import sys; sys.path.insert(0, 'tests'); import model_registry as mr; print(' '.join(mr._exclude(sys.argv[1:])))" $(MODEL_PATH))"; \
	if [[ -z "$$models" ]]; then \
	  echo "All requested models in MODEL_PATH are excluded on $$(uname -m) (see tests/model_lists/exclude.yaml); skipping perf-tests."; \
	  if [[ "$(PERF_REPORT)" == combined ]]; then \
	    echo '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="perf" errors="0" failures="0" skipped="1" tests="1"><testcase classname="perf" name="skipped_excluded_models"><skipped message="Excluded on this architecture"/></testcase></testsuite></testsuites>' > "$$results/report.xml"; \
	  fi; \
	  exit 0; \
	fi; \
	$(PERF_SUITE) --help >/dev/null 2>&1 || { echo "ERROR: spyre-perf-suite is not installed in this image. The perf suite ships as a wheel into hf-adapters-dev; a -minimal image has no perf harness." >&2; exit 1; }; \
	rc=0; \
	for model in $$models; do \
	  slug="$${model//\//_}"; \
	  tag=""; [[ "$(PERF_REPORT)" == split ]] && tag="-$$slug"; \
	  echo "=== perf: $$model ==="; \
	  SENPERFORMANCE="$${SENPERFORMANCE:-2}" \
	  TORCHINDUCTOR_CACHE_DIR="$$results/inductor-logs-$$slug" \
	  PYTHONPATH="$$shim$${PYTHONPATH:+:$$PYTHONPATH}" \
	  $(PERF_SUITE) --hf-only --hf-model "$$model" --no-experimental --stacks torch-spyre \
	    --perf-dir "$$results/perf$$tag" \
	    --report "$$results/report$$tag.txt" \
	    --spyre_kernel_report "$$results/spyre_kernel_report$$tag.txt" \
	    --cpu_kernel_report "$$results/cpu_kernel_report$$tag.txt" \
	    --sdsc_report "$$results/sdsc_report$$tag.txt" || rc=1; \
	  if [[ ! -s "$$results/report$$tag.xml" ]]; then echo "ERROR: spyre-perf-suite wrote no report XML for $$model" >&2; rc=1; fi; \
	done; \
	exit $$rc

# MODULE_CONFIG narrows model-module-tests to one YAML config (matrix-style
# per-config CI jobs pass this); empty = run every config in tests/configs/module_tests.
MODULE_CONFIG ?=
# MODULE_TEST_FILTER partitions one config with pytest's -k expression. CI uses
# this for the measured slow configs; empty keeps local and aggregate runs whole.
MODULE_TEST_FILTER ?=
# --junit-xml is resolved to an absolute path: run_test.sh cd's into each
# test file's own directory before invoking pytest, so a relative path
# would land under that directory instead of RESULTS_DIR.
model-module-tests: ## Run oot_framework module tests (suite key: model_module; MODULE_CONFIG=<file>.yaml narrows to one)
	# Env setup mirrors _test_matrix.yaml's "Run module tests" step: ibm-aiu-setup.sh
	# ends with a chmod of root-owned /tmp/etc that fails on the Spyre image; env vars
	# are already exported by then, so tolerate that failure. One logical shell line
	# (no .ONESHELL, for portability across make versions) via `\` continuations.
	set +e; \
	source "$$HOME/.bashrc"; \
	source /etc/profile.d/ibm-aiu-setup.sh; \
	set -e; \
	_run_test=$$(uv run --active --no-sync python3 -c \
	  "import oot_framework, os; print(os.path.join(os.path.dirname(oot_framework.__file__), 'run_test.sh'))") || { \
	  echo "ERROR: oot_framework is not installed in the active venv. Run 'uv sync --group oot' (see CLAUDE.md) and retry."; \
	  exit 1; \
	}; \
	configs="$(MODULE_CONFIG)"; \
	if [[ -z "$$configs" ]]; then \
	  configs=$$(cd tests/configs/module_tests && ls *.yaml); \
	fi; \
	rc=0; \
	for cfg in $$configs; do \
	  junit_arg=""; \
	  if [[ -n "$(JUNIT_XML)" ]]; then \
	    junit_arg="--junit-xml=$$(cd "$(RESULTS_DIR)" && pwd)/model-module-$${cfg}.xml"; \
	  fi; \
	  TORCH_DEVICE_ROOT="$$PWD" PYTHONPATH="$$PWD$${PYTHONPATH:+:$$PYTHONPATH}" \
	  bash "$$_run_test" "tests/configs/module_tests/$${cfg}" \
	    -p tests.module_capability_plugin $(PYTEST_ARGS) \
	    $(if $(MODULE_TEST_FILTER),-k "$(MODULE_TEST_FILTER)") $${junit_arg} || rc=1; \
	done; \
	exit $$rc

# MODEL_SUPPORT_TOP_K bounds the per-build model-support scan (suite key: model_support) to
# the top-K Hub models per mode; the weekly push-to-clickhouse scan owns the full catalog.
MODEL_SUPPORT_TOP_K ?= 25
MODEL_SUPPORT_MAX_PARAMS ?= 7000000000
model-support-tests: ## Scan the top MODEL_SUPPORT_TOP_K Hub models per mode on this build; capability JUnit in RESULTS_DIR
	set +e; \
	source "$$HOME/.bashrc"; \
	source /etc/profile.d/ibm-aiu-setup.sh; \
	set -e; \
	out="$$(mkdir -p "$(RESULTS_DIR)" && cd "$(RESULTS_DIR)" && pwd)"; \
	day="$$(date -u +%Y-%m-%d)"; \
	rc=0; \
	for mode in generative embedding; do \
	  uv run --active --no-sync python -m tests.spyre.weekly_generation.weekly_test \
	    --mode "$$mode" --fetch --top-k-downloads $(MODEL_SUPPORT_TOP_K) --top-k-trending 0 \
	    --max-params $(MODEL_SUPPORT_MAX_PARAMS) --snapshot-date "$$day" \
	    --write-to-csv "$$out/model-support.csv" || rc=1; \
	done; \
	mkdir -p "$$out/junit-model-support"; \
	uv run --active --no-sync python -m tests.spyre.weekly_generation.capability_junit \
	  --out "$$out/junit-model-support/junit-model-support.xml" \
	  "$$out/model-support-generative.csv" "$$out/model-support-embedding.csv" || rc=1; \
	exit $$rc

# Aggregate target: every suite named in TEST_TYPE (unit|integration|
# regression|trunk|space-separated suite keys), each writing its own flat
# JUnit file into RESULTS_DIR so a caller can glob the whole directory in one
# ClickHouse push. One failing suite doesn't skip the rest; the aggregate's
# exit code still reflects any failure.
# Quality writes benchmark JSON and diagnostics into RESULTS_DIR/quality.
tests: ## Run the suites selected by TEST_TYPE into RESULTS_DIR (quality JSON and per-suite JUnit)
# Keep each suite's JUnit report and let pytest evaluate -k. Call pytest directly
# here because a recursive make turns both test failures and empty selections into exit 2.
ifeq ($(strip $(TEST_TYPE)),integration)
	@matched=0; rc=0; \
	run_integration_suite() { \
	  local suite="$$1" file="$$2" models model result; \
	  local artifact="junit-$${1//_/-}"; \
	  local -a args=(); \
	  models="$$($(PYTHON) -c 'import sys; from tests.model_registry import integration_models; print(*integration_models(sys.argv[2:])[sys.argv[1]])' "$$suite" $(MODEL_PATH))" || return 1; \
	  [ -n "$$models" ] || return 0; \
	  for model in $$models; do args+=(--model-path "$$model"); done; \
	  mkdir -p "$(RESULTS_DIR)/$$artifact" || return 1; \
	  echo "=== running suite: $$suite ==="; \
	  $(PYTEST) $(PYTEST_ARGS) --suite "$$suite" "$$file" $(K_ARGS) "$${args[@]}" --junitxml="$(RESULTS_DIR)/$$artifact/$$artifact.xml"; \
	  result=$$?; \
	  case $$result in \
	    0) matched=1 ;; \
	    5) [ -n "$(MODEL_KEY)" ] ;; \
	    *) return $$result ;; \
	  esac; \
	}; \
	run_integration_suite token_compare $(TOKEN_COMPARE_TEST) || rc=1; \
	run_integration_suite vlm $(VLM_TEST) || rc=1; \
	if [ "$$rc" = 0 ] && [ "$$matched" = 0 ]; then echo "No integration tests selected." >&2; exit 5; fi; \
	exit $$rc
else
	@# Apply the shared default (empty -> regression) and pass literal tier
	@# names / suite keys through unchanged -- same source of truth as
	@# _test_matrix.yaml's resolve-test-type job, so `make tests TEST_TYPE=unit`
	@# matches what CI runs for the "unit" tier via GHA.
	@# An explicit MODEL_PATH always wins; otherwise tests/model_lists/<tier>.yaml (if present) supplies it, so no caller needs to know or pass model names itself.
	@# Integration reads one list per suite above. Perf reads one list
	@# per schedule; any other tier file supplies a flat list of models.
	resolved="$$(scripts/resolve_test_type.sh $(TEST_TYPE))"; \
	model_path="$(MODEL_PATH)"; \
	if [ -z "$$model_path" ] && [ -f "tests/model_lists/$${resolved}.yaml" ]; then \
	  if [ "$$resolved" = perf ]; then \
	    case "$(PERF_SCHEDULE)" in \
	      nightly|weekly) : ;; \
	      *) echo "ERROR: PERF_SCHEDULE must be nightly or weekly (got '$(PERF_SCHEDULE)')" >&2; exit 1 ;; \
	    esac; \
	    model_path="$$(awk -v want="$(PERF_SCHEDULE)" ' \
	      /^[A-Za-z0-9_]+:/ { sect = substr($$1, 1, length($$1) - 1); next } \
	      sect == want && $$1 == "-" { print $$2 } \
	    ' "tests/model_lists/$${resolved}.yaml" | tr '\n' ' ')"; \
	    if [ -z "$$(echo $$model_path)" ]; then echo "ERROR: no models parsed from tests/model_lists/$${resolved}.yaml for PERF_SCHEDULE=$(PERF_SCHEDULE) -- check the file's section/list format" >&2; exit 1; fi; \
	  else \
	    model_path="$$(grep -E '^[[:space:]]*-[[:space:]]' "tests/model_lists/$${resolved}.yaml" | sed -E 's/^[[:space:]]*-[[:space:]]*//' | tr '\n' ' ')"; \
	    if [ -z "$$(echo $$model_path)" ]; then echo "ERROR: no models parsed from tests/model_lists/$${resolved}.yaml -- expected a flat '- path' list" >&2; exit 1; fi; \
	  fi; \
	fi; \
	case " $$resolved " in \
	  *" regression "*|*" trunk "*) suites="adapter_coverage smoke load token_compare model_components embed_compare sentence_transformers_multimodal vlm reranker_compare masked_lm_compare question_answering_compare seq_classification_compare token_classification_compare image_classification_compare object_detection_compare structured_decision_compare decision_compare yolo_compare time_series_compare ctc_compare transducer_compare model_module" ;; \
	  *" unit "*) suites="adapter_coverage load token_compare embed_compare sentence_transformers_multimodal vlm reranker_compare masked_lm_compare question_answering_compare seq_classification_compare token_classification_compare image_classification_compare object_detection_compare structured_decision_compare decision_compare yolo_compare time_series_compare ctc_compare transducer_compare model_module" ;; \
		  " perf ") suites="perf" ;; \
	  " token_compare ") echo "TEST_TYPE=token_compare is not a valid tier -- use TEST_TYPE=integration to run integration coverage, or include 'token_compare' in a multi-suite combo (e.g. TEST_TYPE=\"token_compare load\")."; exit 1 ;; \
	  *) suites="$$resolved" ;; \
	esac; \
	mkdir -p "$(RESULTS_DIR)"; \
	rc=0; \
	for suite in $$suites; do \
	  echo "=== running suite: $$suite ==="; \
	  case "$$suite" in \
	    adapter_coverage) mkdir -p "$(RESULTS_DIR)/junit-adapter-coverage" && $(MAKE) adapter-coverage-tests JUNIT_XML="$(RESULTS_DIR)/junit-adapter-coverage/junit-adapter-coverage.xml" || rc=1 ;; \
	    smoke)            mkdir -p "$(RESULTS_DIR)/junit-smoke" && $(MAKE) smoke-tests            JUNIT_XML="$(RESULTS_DIR)/junit-smoke/junit-smoke.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    multibatch)       mkdir -p "$(RESULTS_DIR)/junit-multibatch" && $(MAKE) multibatch-tests JUNIT_XML="$(RESULTS_DIR)/junit-multibatch/junit-multibatch.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    load)             mkdir -p "$(RESULTS_DIR)/junit-load" && $(MAKE) load-tests             JUNIT_XML="$(RESULTS_DIR)/junit-load/junit-load.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    token_compare)    mkdir -p "$(RESULTS_DIR)/junit-token-compare" && $(MAKE) token-compare-tests     JUNIT_XML="$(RESULTS_DIR)/junit-token-compare/junit-token-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    model_components) mkdir -p "$(RESULTS_DIR)/junit-model-components" && $(MAKE) model-components-tests JUNIT_XML="$(RESULTS_DIR)/junit-model-components/junit-model-components.xml" || rc=1 ;; \
	    embed_compare)    mkdir -p "$(RESULTS_DIR)/junit-embed-compare" && $(MAKE) embed-compare-tests     JUNIT_XML="$(RESULTS_DIR)/junit-embed-compare/junit-embed-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    sentence_transformers_multimodal)             mkdir -p "$(RESULTS_DIR)/junit-sentence-transformers-multimodal" && $(MAKE) sentence_transformers_multimodal_tests JUNIT_XML="$(RESULTS_DIR)/junit-sentence-transformers-multimodal/junit-sentence-transformers-multimodal.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    vlm)              mkdir -p "$(RESULTS_DIR)/junit-vlm" && $(MAKE) vlm-tests               JUNIT_XML="$(RESULTS_DIR)/junit-vlm/junit-vlm.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    reranker_compare) mkdir -p "$(RESULTS_DIR)/junit-reranker-compare" && $(MAKE) reranker-tests          JUNIT_XML="$(RESULTS_DIR)/junit-reranker-compare/junit-reranker-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    masked_lm_compare) mkdir -p "$(RESULTS_DIR)/junit-masked-lm-compare" && $(MAKE) masked-lm-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-masked-lm-compare/junit-masked-lm-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    question_answering_compare) mkdir -p "$(RESULTS_DIR)/junit-question-answering-compare" && $(MAKE) question-answering-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-question-answering-compare/junit-question-answering-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    seq_classification_compare) mkdir -p "$(RESULTS_DIR)/junit-seq-classification-compare" && $(MAKE) seq-classification-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-seq-classification-compare/junit-seq-classification-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    token_classification_compare) mkdir -p "$(RESULTS_DIR)/junit-token-classification-compare" && $(MAKE) token-classification-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-token-classification-compare/junit-token-classification-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    image_classification_compare) mkdir -p "$(RESULTS_DIR)/junit-image-classification-compare" && $(MAKE) image-classification-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-image-classification-compare/junit-image-classification-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    object_detection_compare) mkdir -p "$(RESULTS_DIR)/junit-object-detection-compare" && $(MAKE) object-detection-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-object-detection-compare/junit-object-detection-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    structured_decision_compare) mkdir -p "$(RESULTS_DIR)/junit-structured-decision-compare" && $(MAKE) structured-decision-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-structured-decision-compare/junit-structured-decision-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    decision_compare) mkdir -p "$(RESULTS_DIR)/junit-decision-compare" && $(MAKE) decision-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-decision-compare/junit-decision-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    yolo_compare)     mkdir -p "$(RESULTS_DIR)/junit-yolo-compare" && $(MAKE) yolo-compare-tests      JUNIT_XML="$(RESULTS_DIR)/junit-yolo-compare/junit-yolo-compare.xml" MODEL_KEY="$(MODEL_KEY)" || rc=1 ;; \
	    time_series_compare) mkdir -p "$(RESULTS_DIR)/junit-time-series-compare" && $(MAKE) time-series-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-time-series-compare/junit-time-series-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    ctc_compare)      mkdir -p "$(RESULTS_DIR)/junit-ctc-compare" && $(MAKE) ctc-compare-tests       JUNIT_XML="$(RESULTS_DIR)/junit-ctc-compare/junit-ctc-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    transducer_compare) mkdir -p "$(RESULTS_DIR)/junit-transducer-compare" && $(MAKE) transducer-compare-tests JUNIT_XML="$(RESULTS_DIR)/junit-transducer-compare/junit-transducer-compare.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" || rc=1 ;; \
	    model_module)     $(MAKE) model-module-tests      JUNIT_XML=1 RESULTS_DIR="$(RESULTS_DIR)" MODULE_CONFIG="$(MODULE_CONFIG)" || rc=1; \
	                      for f in "$(RESULTS_DIR)"/model-module-*.xml; do \
	                        [ -e "$$f" ] || continue; \
	                        base="junit-$$(basename "$$f" .xml)"; \
	                        mkdir -p "$(RESULTS_DIR)/$$base"; \
	                        mv "$$f" "$(RESULTS_DIR)/$$base/$$base.xml"; \
	                      done ;; \
	    model_support)    $(MAKE) model-support-tests RESULTS_DIR="$(RESULTS_DIR)" || rc=1 ;; \
	    edge_cases)       mkdir -p "$(RESULTS_DIR)/junit-edge-cases" && $(MAKE) edge-cases-tests        JUNIT_XML="$(RESULTS_DIR)/junit-edge-cases/junit-edge-cases.xml" MODEL_KEY="$(MODEL_KEY)" MODEL_PATH="$$model_path" EDGE_CASE_FILE="$(EDGE_CASE_FILE)" || rc=1 ;; \
	    perf)             if [ "$(BENCH_MODE)" != replace ]; then $(MAKE) perf-tests RESULTS_DIR="$(RESULTS_DIR)" MODEL_PATH="$$model_path" PERF_REPORT=combined || rc=1; fi; \
	                      if [ "$(BENCH_MODE)" != off ]; then $(MAKE) bench-perf RESULTS_DIR="$(RESULTS_DIR)" MODEL_PATH="$$model_path" || { echo "bench-perf failed" >&2; [ "$(BENCH_MODE)" = side-by-side ] && [ "$(BENCH_REQUIRED)" != 1 ] || rc=1; }; fi ;; \
	    quality)          $(MAKE) bench-quality MODEL_PATH="$(MODEL_PATH)" BENCH_RESULTS_DIR="$(RESULTS_DIR)/quality" || rc=1 ;; \
	    *) echo "Unknown suite key '$$suite'. Valid: adapter_coverage smoke multibatch load token_compare model_components embed_compare sentence_transformers_multimodal vlm reranker_compare masked_lm_compare question_answering_compare seq_classification_compare token_classification_compare image_classification_compare object_detection_compare structured_decision_compare decision_compare yolo_compare time_series_compare ctc_compare transducer_compare model_module model_support edge_cases perf quality"; rc=1 ;; \
	  esac; \
	done; \
	exit $$rc
endif

test: tests  ## Alias for `tests`, matching torch-spyre's Makefile target name.
