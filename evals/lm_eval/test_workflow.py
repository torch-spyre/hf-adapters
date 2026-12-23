"""Offline checks of CI scheduling, planning, and tested-software provenance."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def workflow(name):
    # BaseLoader preserves GitHub's `on` key rather than treating it as True.
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


def step(job, name):
    return next(item for item in job["steps"] if item.get("name") == name)


def test_ifeval_uses_the_shared_tokenizer_before_inference():
    writer = workflow("add_or_remove_artifacts_from_cache.yaml")["jobs"]["update_cache"]
    reader = workflow("_lm-eval.yaml")["jobs"]["evaluate"]
    assert reader["env"]["NLTK_DATA"] == writer["env"]["NLTK_DATA"]
    warm = step(writer, "Warm IFEval English tokenizer")
    assert "cache_ifeval_punkt.py" in warm["run"]
    checkout_id = step(writer, "Checkout Code")["id"]
    outcome = f"steps.{checkout_id}.outcome"
    after_hf_failure = {"success()": False, "cancelled()": False, outcome: "success"}
    assert condition(warm["if"], after_hf_failure)
    assert not condition(warm["if"], {**after_hf_failure, outcome: "failure"})
    assert not condition(warm["if"], {**after_hf_failure, "cancelled()": True})
    check = step(reader, "Verify offline IFEval tokenizer")
    assert check["if"] == "matrix.benchmark == 'ifeval'"
    names = [item.get("name") for item in reader["steps"]]
    position = names.index(check["name"])
    assert names.index("Install pinned eval dependencies") < position
    assert position < names.index("Run the LM evaluation case through spyre-bench")


def condition(expression, values):
    """Evaluate the boolean/string subset used by the checked-in job gates."""
    expression = expression.removeprefix("${{").removesuffix("}}")
    for name, value in sorted(values.items(), key=lambda item: -len(item[0])):
        expression = expression.replace(name, repr(value))
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    return eval(
        f"({expression.strip()})",
        {"__builtins__": {}},
        {"contains": lambda text, needle: needle in text, "format": str.format},
    )


@pytest.mark.parametrize(
    "tier,selected",
    [
        ("regression", False),
        ("trunk", False),
        ("quality", True),
        ("smoke quality", True),
        ("smoke", False),
        ("integration", False),
        ("unit", False),
        ("perf", False),
        ("quality_extra", False),
    ],
)
@pytest.mark.parametrize("resolve_result", ["success", "skipped", "failure"])
def test_quality_job_selection(tier, selected, resolve_result):
    job = workflow("_test_matrix.yaml")["jobs"]["spyre-quality-tests"]
    values = {
        "cancelled()": False,
        "needs.resolve-torch-spyre.result": resolve_result,
        "needs.resolve-test-type.outputs.test_type": tier,
        "inputs.skip_tests": False,
        "inputs.edge_cases_only": False,
    }
    assert condition(job["if"], values) == (selected and resolve_result != "failure")
    for blocker in ("cancelled()", "inputs.skip_tests", "inputs.edge_cases_only"):
        assert not condition(job["if"], {**values, blocker: True})


def test_quality_dispatch_uses_only_the_catalog_for_model_selection():
    caller = workflow("test_pull_request.yaml")["jobs"]["run-tests"]["with"]
    dispatch = {"inputs.test_type": "quality", "inputs.quality_models": "Qwen/Qwen3-8B"}
    inputs = {
        "inputs.test_type": condition(caller["test_type"], dispatch),
        "inputs.models": condition(caller["models"], dispatch),
        "inputs.skip_tests": False,
        "inputs.edge_cases_only": False,
    }
    jobs = workflow("_test_matrix.yaml")["jobs"]
    registry = jobs["generate-matrix"]["if"]
    assert not condition(registry, inputs)
    models = jobs["spyre-quality-tests"]["with"]["models"]
    assert condition(models, inputs) == "Qwen/Qwen3-8B"

    # Mixed suites and the independent edge-case override still need registry models.
    assert condition(registry, {**inputs, "inputs.test_type": "smoke quality"})
    assert condition(registry, {**inputs, "inputs.edge_cases_only": True})


@pytest.mark.parametrize(
    "quality_result", ["success", "skipped", "failure", "cancelled"]
)
def test_quality_failure_reaches_required_check(quality_result):
    job = workflow("_test_matrix.yaml")["jobs"]["run-spyre-unit-tests"]
    assert "spyre-quality-tests" in job["needs"]
    values = {f"needs.{name}.result": "success" for name in job["needs"]}
    values["needs.spyre-quality-tests.result"] = quality_result
    script = job["steps"][0]["run"]
    rendered = re.sub(
        r"\$\{\{.*?\}\}",
        lambda match: str(condition(match.group(), values)).lower(),
        script,
        flags=re.DOTALL,
    )
    result = subprocess.run(["bash", "-e", "-c", rendered], capture_output=True)
    assert result.returncode == (1 if quality_result in {"failure", "cancelled"} else 0)


def test_callers_share_evaluator_and_forward_tested_stack():
    matrix = workflow("_test_matrix.yaml")["jobs"]["spyre-quality-tests"]
    demand = workflow("bench-on-demand.yml")["jobs"]["quality"]
    pr = workflow("test_pull_request.yaml")
    caller = pr["jobs"]["run-tests"]
    assert caller["uses"] == "./.github/workflows/_test_matrix.yaml"
    assert pr["on"]["workflow_dispatch"]["inputs"]["test_type"]["options"] == [
        "regression",
        "quality",
    ]
    assert caller["with"]["test_type"] == "${{ inputs.test_type || 'regression' }}"
    assert "inputs.quality_models" in caller["with"]["models"]
    assert matrix["uses"] == demand["uses"] == "./.github/workflows/_lm-eval.yaml"
    assert matrix["secrets"] == demand["secrets"] == "inherit"
    for name in ("ref", "repository", "models", "image_label", "prebaked_image"):
        assert matrix["with"][name] == "${{ inputs." + name + " }}"
    assert matrix["with"]["torch_spyre_sha"] == (
        "${{ needs.resolve-torch-spyre.outputs.torch_spyre_sha }}"
    )
    core = workflow("_lm-eval.yaml")["jobs"]
    build = next(s for s in core["evaluate"]["steps"] if s.get("id") == "build")
    assert build["with"]["ref"] == "${{ needs.plan.outputs.source_sha }}"
    for name in ("repository", "prebaked_image", "torch_spyre_sha"):
        assert build["with"][name] == "${{ inputs." + name + " }}"
    assert core["evaluate"]["runs-on"][-1] == "${{ inputs.image_label }}"
    checkout = next(
        s for s in core["plan"]["steps"] if "checkout@" in s.get("uses", "")
    )
    assert checkout["with"]["ref"] == "${{ inputs.ref || github.sha }}"
    assert (
        checkout["with"]["repository"] == "${{ steps.repository.outputs.repository }}"
    )
    dispatch = workflow("integration-tests.yaml")["on"]["workflow_dispatch"]
    assert "quality" in dispatch["inputs"]["test_type"]["options"]


@pytest.mark.parametrize("run_id", ["", "873e75d0-ef7d-42a7-b481-2b802c55178a"])
def test_integration_quality_run_id_reaches_bench(run_id):
    integration = workflow("integration-tests.yaml")["jobs"]
    matrix = workflow("_test_matrix.yaml")["jobs"]
    worker = workflow("_lm-eval.yaml")["jobs"]["evaluate"]
    launch = step(worker, "Run the LM evaluation case through spyre-bench")
    caller = integration["run-tests"]["with"]
    quality = matrix["spyre-quality-tests"]["with"]
    threaded = condition(caller["run_id"], {"inputs.run_id": run_id})
    bench_id = condition(quality["bench_run_id"], {"inputs.run_id": threaded})
    run_env = launch["env"]["BENCH_RUN_ID"]
    assert condition(run_env, {"inputs.bench_run_id": bench_id}) == run_id

    # Reusable workflows share the caller's artifact namespace.
    uploads = [
        item
        for job in (integration["provenance"], matrix["resolve-test-type"])
        for item in job["steps"]
        if item.get("with", {}).get("name") == "run-id"
        and condition(item["if"], {"inputs.run_id": run_id})
    ]
    assert len(uploads) == (1 if run_id else 0)


@pytest.mark.parametrize(
    "schedule,purpose,quality,expected",
    [
        ("weekly", "weekly", False, True),
        ("weekly", "on-demand", False, False),
        ("nightly", "nightly", False, False),
        ("", "on-demand", False, False),
        ("", "on-demand", True, True),
    ],
)
def test_quality_follows_the_weekly_perf_dispatch(schedule, purpose, quality, expected):
    jobs = workflow("bench-on-demand.yml")["jobs"]
    ctx = {
        "needs.check.outputs.quality": str(quality).lower(),
        "needs.check.outputs.perf_schedule": schedule,
        "inputs.purpose": purpose,
    }
    assert condition(jobs["quality"]["if"], ctx) == expected
    for value in ("models", "run_id"):
        # A weekly perf model filter or run identity must not leak into the companion run.
        supplied = dict(ctx, **{"inputs." + value: "perf-value"})
        key = "bench_run_id" if value == "run_id" else value
        assert condition(jobs["quality"]["with"][key], supplied) == (
            "perf-value" if quality else ""
        )


def run_shell(script, tmp_path, **env):
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "GITHUB_OUTPUT": str(output),
            **env,
        },
        capture_output=True,
        text=True,
    )
    return result, output


@pytest.mark.parametrize(
    "models", ["", "Qwen/Qwen3-8B unsloth/Meta-Llama-3.1-8B-Instruct"]
)
def test_plan_executes_with_default_or_explicit_models(tmp_path, models):
    config = ROOT / "evals/lm_eval/benchmarks.yaml"
    suite = yaml.safe_load(config.read_text())
    plan = step(workflow("_lm-eval.yaml")["jobs"]["plan"], "Select spyre-bench cases")
    result, output = run_shell(
        plan["run"],
        tmp_path,
        EVAL_MODELS=models,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    matrix = json.loads(outputs["matrix"])["include"]
    expected = (
        models.split()
        or yaml.safe_load((ROOT / "evals/lm_eval/models.yaml").read_text())["weekly"][
            "models"
        ]
    )
    assert [(row["model"], row["benchmark"]) for row in matrix] == [
        (model, spec["id"]) for model in expected for spec in suite["benchmarks"]
    ]
    assert len({row["case"] for row in matrix}) == len(matrix)
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    assert outputs["source_sha"] == sha


def test_unknown_debug_model_fails_before_allocating_cards(tmp_path):
    plan = step(workflow("_lm-eval.yaml")["jobs"]["plan"], "Select spyre-bench cases")
    result, _ = run_shell(plan["run"], tmp_path, EVAL_MODELS="not/in-catalog")
    assert (
        result.returncode != 0 and "outside the LM evaluation catalog" in result.stderr
    )


@pytest.mark.parametrize(
    "repository", ["user/fork", "https://github.com/user/fork.git"]
)
def test_plan_accepts_repository_formats(tmp_path, repository):
    plan = workflow("_lm-eval.yaml")["jobs"]["plan"]
    result, output = run_shell(
        step(plan, "Resolve repository for checkout")["run"],
        tmp_path,
        EVAL_REPOSITORY=repository,
        GITHUB_SERVER_URL="https://github.com",
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text().strip() == "repository=user/fork"


@pytest.mark.parametrize(
    "prebaked,pin,ok",
    [("true", "", True), ("false", "b" * 40, True), ("false", "c" * 40, False)],
)
def test_identity_records_installed_stack_and_rejects_wrong_pin(
    tmp_path, prebaked, pin, ok
):
    capture = step(
        workflow("_lm-eval.yaml")["jobs"]["evaluate"],
        "Capture tested artifact identity",
    )
    # Exercise the workflow shell with a mock image checkout and identity CLI.
    # Hash derivation itself belongs to torch-spyre; this checks its installed input.
    mocks = """
git() { printf '%s\\n' "$MOCK_SPYRE_SHA"; }
python3() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --installed) shift; delta="$1" ;;
      --output-file) shift; output="$1" ;;
    esac
    shift
  done
  printf 'derived|base|%s\\n' "$delta" > "$output"
}
"""
    identity = tmp_path / "identity"
    result, output = run_shell(
        mocks + capture["run"],
        tmp_path,
        EVAL_IDENTITY_DIR=str(identity),
        IDENTITY_ROOT=str(tmp_path / "library"),
        HF_ADAPTERS_SHA="a" * 40,
        PREBAKED_IMAGE=prebaked,
        TORCH_SPYRE_SHA=pin,
        MOCK_SPYRE_SHA="b" * 40,
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
    )
    assert (result.returncode == 0) == ok, result.stderr
    record = identity / "artifact-id.txt"
    if not ok:
        assert not record.exists()
        return
    assert output.read_text().strip() == "artifact_id=derived"
    installed = "hf-adapters@" + "a" * 12
    if prebaked == "false":
        installed += " torch-spyre@" + "b" * 12
        assert (identity / "torch-spyre-sha.txt").read_text().strip() == "b" * 40
    else:
        assert not (identity / "torch-spyre-sha.txt").exists()
    assert record.read_text().strip() == f"derived|base|{installed}"


@pytest.mark.parametrize("artifact_id", ["derived", ""])
def test_quality_records_runner_and_dispatch_pins(tmp_path, artifact_id):
    caller = workflow("bench-on-demand.yml")["jobs"]["quality"]["with"]
    evaluate = workflow("_lm-eval.yaml")["jobs"]["evaluate"]
    describe = step(evaluate, "Describe the runner and the subject")
    dispatch = {
        "inputs.prebaked_image": "image:latest",
        "inputs.subject_attrs": "subject.dep.torch-spyre=abc1234,subject.lineage=weekly",
    }
    context = {
        "inputs.image_ref": condition(caller["image_ref"], dispatch),
        "inputs.subject_attrs": condition(caller["subject_attrs"], dispatch),
        "inputs.ref": "main",
        "github.ref_name": "main",
        "steps.artifact-identity.outputs.artifact_id": artifact_id,
        "steps.build.outputs.target_sha": "a" * 40,
        "needs.plan.outputs.source_sha": "b" * 40,
    }
    env_file = tmp_path / "env"
    result, _ = run_shell(
        describe["run"],
        tmp_path,
        GITHUB_WORKSPACE=str(tmp_path),
        GITHUB_ENV=str(env_file),
        RUNNER_NAME="quality-pod",
        **{key: condition(expr, context) for key, expr in describe["env"].items()},
    )
    assert result.returncode == 0, result.stderr
    env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert env["BENCH_SUBJECT_ID"] == (artifact_id or "image:latest")
    assert set(env["BENCH_SUBJECT_ATTRS"].split(",")) == {
        "subject.dep.hf-adapters=" + "a" * 40,
        "subject.dep.torch-spyre=abc1234",
        "subject.lineage=weekly",
    }
    runner = json.loads(Path(env["BENCH_ENV_FILE"]).read_text())
    assert runner["node"] == "quality-pod"
    assert not runner["qualified"]
    assert runner["clean"]["exclusive"] == "none"


@pytest.mark.parametrize("exit_code", [0, 1, 2])
def test_quality_streams_before_exit_and_keeps_case_status(tmp_path, exit_code):
    evaluate = workflow("_lm-eval.yaml")["jobs"]["evaluate"]
    launch = step(evaluate, "Run the LM evaluation case through spyre-bench")
    # Simulate an engine that captures stdout. Only finish once progress has
    # reached the step console, or fail distinctly if it was buffered.
    make = tmp_path / "make"
    make.write_text(r"""#!/bin/bash
set -e
mkdir -p "$RUNNER_TEMP/lm-eval-bench/cases"
echo diagnostic > "$RUNNER_TEMP/lm-eval-bench/cases/stderr.log"
if [[ "$CASE_STATUS" == 2 ]]; then exit 2; fi  # Failed before worker startup.
touch "$RUNNER_TEMP/lm-eval-bench/run.json"
dir="$LM_EVAL_OUTPUT_DIR/attachments/model/task"
mkdir -p "$dir"
printf 'progress\r' > "$dir/run.log"
for ((i=0; i<100; i++)); do
  if grep -q progress "$RUNNER_TEMP/console"; then
    printf 'final bytes' >> "$dir/run.log"
    exit "$CASE_STATUS"
  fi
  sleep 0.05
done
exit 99
""")
    make.chmod(0o755)
    mocks = """
source() { :; }
uv() { :; }
export PATH="$RUNNER_TEMP:$PATH"
exec > "$RUNNER_TEMP/console"
"""
    result, _ = run_shell(
        mocks + launch["run"],
        tmp_path,
        CLONED_HF_ADAPTERS_DIR=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        EVAL_RESULTS=str(tmp_path / "results"),
        CASE_STATUS=str(exit_code),
    )
    assert result.returncode == exit_code, result.stderr
    console = (tmp_path / "console").read_bytes()
    if exit_code != 2:
        log = tmp_path / "results/attachments/model/task/run.log"
        assert log.read_bytes() == b"progress\rfinal bytes"
        assert console.count(b"progress\nfinal bytes") == 1
    assert (b"diagnostic" in console) == (exit_code != 0)


def test_failed_quality_jobs_preserve_archives_and_identity():
    evaluate = workflow("_lm-eval.yaml")["jobs"]["evaluate"]
    launch = step(evaluate, "Run the LM evaluation case through spyre-bench")
    assert "if" not in launch
    assert launch["env"]["CASE_NAME"] == "${{ matrix.case }}"
    assert 'BENCH_CASES="$CASE_NAME"' in launch["run"]
    assert "continue-on-error" not in evaluate
    assert evaluate["strategy"]["fail-fast"] == "false"
    assert evaluate["strategy"]["max-parallel"] == (
        "${{ fromJSON(vars.LM_EVAL_MAX_PARALLEL || '20') }}"
    )
    for name in (
        "Preserve artifact identity with results",
        "Publish metric summary",
        "Upload results and per-benchmark logs",
    ):
        assert step(evaluate, name)["if"] == "always()"
    upload = step(evaluate, "Upload results and per-benchmark logs")
    assert upload["with"]["name"] == "${{ matrix.case }}"
