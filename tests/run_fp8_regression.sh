#!/usr/bin/env bash
# FP8 regression: run every FP8 checkpoint of the model registry
# ("quant": "fp8") through the standard Spyre suites once per fp8_mode,
# then the FP8-specific test (tests/spyre/test_fp8_spyre.py).
#
# The standard suites never pass fp8_mode; --fp8-mode (tests/conftest.py)
# switches the default for the whole pytest run, so the same tests exercise
# FP8 -> bf16 at load ("dequantize") and FP8 resident on the card
# ("weight_only").
#
# Usage (on a Spyre pod, from the repo root; normally via the Makefile):
#   make fp8-regression-tests
#   make fp8-regression-tests FP8_MODES=weight_only MODEL_PATH=Qwen/Qwen3-0.6B-FP8
#   RESULTS_DIR=out bash tests/run_fp8_regression.sh   # + one JUnit file per run
#
# Environment: PYTEST, PYTHON, PYTEST_ARGS (as in the Makefile), FP8_MODES
# (default "dequantize weight_only"), MODEL_PATH (space-separated FP8 paths;
# default: every FP8 registry entry), RESULTS_DIR (optional JUnit output).
# Exits non-zero if any run failed; a failing run does not stop the others.

set -uo pipefail

PYTEST=${PYTEST:-"uv run --active --no-sync pytest"}
PYTHON=${PYTHON:-"uv run --active --no-sync python3"}
PYTEST_ARGS=${PYTEST_ARGS:-}
FP8_MODES=${FP8_MODES:-"dequantize weight_only"}
RESULTS_DIR=${RESULTS_DIR:-}

MODELS=${MODEL_PATH:-}
if [[ -z "${MODELS// /}" ]]; then
    # shellcheck disable=SC2086  # PYTHON is a command line, split on purpose
    MODELS=$($PYTHON -c "import sys; sys.path.insert(0, 'tests'); import model_registry as mr; print(' '.join(i['path'] for i in mr.CAUSAL_LM_MODELS.values() if i.get('quant') == 'fp8'))") || {
        echo "ERROR: could not read FP8 models from tests/model_registry.py" >&2
        exit 1
    }
fi
if [[ -z "${MODELS// /}" ]]; then
    echo "ERROR: no FP8 models to test" >&2
    exit 1
fi
[[ -n "$RESULTS_DIR" ]] && mkdir -p "$RESULTS_DIR"

failed=()
summary=()

# run <label> <pytest args...>
run() {
    local label=$1
    shift
    local junit=()
    if [[ -n "$RESULTS_DIR" ]]; then
        junit=("--junitxml=$RESULTS_DIR/junit-fp8-$(echo "$label" | tr -c 'A-Za-z0-9_.-' '_').xml")
    fi
    echo "===== $label"
    # shellcheck disable=SC2086  # PYTEST / PYTEST_ARGS are split on purpose
    if $PYTEST $PYTEST_ARGS "$@" "${junit[@]}"; then
        summary+=("PASS  $label")
    else
        summary+=("FAIL  $label")
        failed+=("$label")
    fi
}

model_args=()
for model in $MODELS; do
    model_args+=(--model-path "$model")
done

for mode in $FP8_MODES; do
    for model in $MODELS; do
        # test_load_spyre.py also has embedding / masked-LM / ... loaders that
        # --model-path would force a causal LM through; keep the causal one.
        run "load [$mode] $model" --fp8-mode "$mode" \
            tests/spyre/test_load_spyre.py --model-path "$model" -k test_load_causal_lm
        run "smoke [$mode] $model" --fp8-mode "$mode" \
            tests/spyre/test_e2e_smoke_spyre.py --model-path "$model"
        run "token_compare [$mode] $model" --fp8-mode "$mode" \
            tests/spyre/test_e2e_token_compare_spyre.py --model-path "$model"
        run "multibatch [$mode] $model" --fp8-mode "$mode" \
            tests/spyre/test_e2e_multibatch_spyre.py --model-path "$model"
    done
done
# Sets fp8_mode per test itself (bf16 / dequantize / weight_only).
run "fp8_spyre" tests/spyre/test_fp8_spyre.py "${model_args[@]}"

echo
echo "===== FP8 regression summary"
printf '%s\n' "${summary[@]}"
if ((${#failed[@]})); then
    echo "${#failed[@]} of ${#summary[@]} runs failed" >&2
    exit 1
fi
echo "all ${#summary[@]} runs passed"
