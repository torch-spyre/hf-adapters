"""The pure half of collect_retry_benches.py, plus its couplings to the workflow.

No GitHub API and no network: every case here drives a pure function, or reads
bench-on-demand.yml to check a name the script and the workflow must share.
"""

import importlib.util
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / ".github" / "scripts" / "collect_retry_benches.py"
_WORKFLOW = _ROOT / ".github" / "workflows" / "bench-on-demand.yml"

_SPEC = importlib.util.spec_from_file_location("collect_retry_benches", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
collect = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collect)


def _workflow() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text())


def test_a_descriptor_becomes_its_models_retry_entry() -> None:
    entries = collect.build_matrix([{"model": "ibm-granite/granite-4.1-8b"}])
    assert entries == [{"model": "ibm-granite/granite-4.1-8b"}]


def test_the_job_key_the_shared_action_stamps_in_is_dropped() -> None:
    """The artifact name already scoped the descriptor; job_key is not a knob."""
    entries = collect.build_matrix([{"model": "Qwen/Qwen3-0.6B", "job_key": "bench"}])
    assert entries == [{"model": "Qwen/Qwen3-0.6B"}]


def test_the_single_smoke_leg_retries_under_an_empty_model() -> None:
    assert collect.build_matrix([{"model": ""}]) == [{"model": ""}]
    assert collect.build_matrix([{}]) == [{"model": ""}]


def test_a_model_that_failed_twice_is_retried_once() -> None:
    entries = collect.build_matrix([{"model": "a/b"}, {"model": "a/b"}])
    assert entries == [{"model": "a/b"}]


def test_the_final_wave_skips_what_the_early_wave_claimed() -> None:
    early = collect.build_matrix([{"model": "a/b"}])
    # The final wave re-reads every descriptor, the early wave's included.
    final = collect.build_matrix(
        [{"model": "a/b"}, {"model": "c/d"}],
        exclude=[collect.entry_key(e) for e in early],
    )
    assert final == [{"model": "c/d"}]


def test_an_empty_exclude_costs_no_leg_its_retry() -> None:
    """A wave that was skipped or claimed nothing must exclude nothing."""
    final = collect.build_matrix([{"model": "a/b"}], exclude=[])
    assert final == [{"model": "a/b"}]


def test_descriptors_are_scoped_to_this_attempt_and_to_bench() -> None:
    artifacts = {
        "failed-suite-1-bench-0": 1,
        "failed-suite-1-bench-3": 2,
        # Another suite type, were this workflow ever to grow one.
        "failed-suite-1-smoke-0": 3,
        # An earlier attempt, whose artifacts outlive it.
        "failed-suite-2-bench-0": 4,
        "lm-eval-granite": 5,
    }
    selected = collect.select(artifacts, collect.descriptor_prefix("1"))
    assert sorted(selected) == ["failed-suite-1-bench-0", "failed-suite-1-bench-3"]


def test_the_prefix_matches_the_name_the_shared_action_uploads() -> None:
    action = yaml.safe_load(
        (_ROOT / ".github/actions/save-failed-suite-descriptor/action.yml").read_text()
    )
    upload = next(
        s for s in action["runs"]["steps"] if "upload-artifact" in (s.get("uses") or "")
    )
    name = upload["with"]["name"]
    rendered = (
        name.replace("${{ github.run_attempt }}", "1")
        .replace("${{ inputs.job_key }}", collect.JOB_KEY)
        .replace("${{ strategy.job-index }}", "0")
    )
    assert rendered.startswith(collect.descriptor_prefix("1"))


def test_the_fanin_job_name_matches_the_job_the_poller_waits_on() -> None:
    """A rename on either side leaves the poller waiting out its deadline."""
    jobs = _workflow()["jobs"]
    assert jobs["bench_legs_complete"]["name"] == collect.FANIN_JOB_NAME


def _collector_steps() -> list[str]:
    invocation = "python3 .github/scripts/collect_retry_benches.py"
    steps = [
        step.get("run", "")
        for job in _workflow()["jobs"].values()
        for step in job.get("steps") or []
        if invocation in (step.get("run") or "")
    ]
    # One per wave: the early (polling) collector and the final one.
    assert len(steps) == 2, steps
    return steps


def test_one_wave_polls_and_the_other_takes_what_it_left() -> None:
    early, final = sorted(
        _collector_steps(), key=lambda s: "--wait-for-failure" not in s
    )
    assert "--wait-for-failure" in early and "--exclude-matrix" not in early
    assert "--exclude-matrix=" in final and "--wait-for-failure" not in final


def test_the_early_wave_is_only_ever_a_head_start() -> None:
    """A 502 in the early collector must not skip the wave that covers for it."""
    jobs = _workflow()["jobs"]
    assert jobs["collect_failed_benches_early"]["continue-on-error"] is True
    assert "continue-on-error" not in jobs["collect_failed_benches"]


def test_the_polling_job_outlives_the_deadline_it_passes() -> None:
    """The script's own graceful give-up must fire before the job times out."""
    jobs = _workflow()["jobs"]
    early = jobs["collect_failed_benches_early"]
    step = next(s for s in early["steps"] if "--deadline-secs" in (s.get("run") or ""))
    flag = next(w for w in step["run"].split() if w.startswith("--deadline-secs="))
    deadline_secs = int(flag.split("=", 1)[1])
    assert deadline_secs < early["timeout-minutes"] * 60


def test_both_retry_waves_stay_advisory_like_the_first_attempt() -> None:
    """This workflow has never been a gate; a retry must not make it one."""
    jobs = _workflow()["jobs"]
    for name in ("bench_retry", "bench_retry_final"):
        assert jobs[name]["continue-on-error"] is True


def test_each_retry_wave_reads_its_own_collector() -> None:
    jobs = _workflow()["jobs"]
    for name, collector in (
        ("bench_retry", "collect_failed_benches_early"),
        ("bench_retry_final", "collect_failed_benches"),
    ):
        job = jobs[name]
        assert collector in job["needs"]
        assert f"needs.{collector}.outputs.has_failed == 'true'" in job["if"]
        assert (
            f"fromJSON(needs.{collector}.outputs.matrix)" in job["strategy"]["matrix"]
        )
        # Without !cancelled() an implicit success() gate skips the job.
        assert "!cancelled()" in job["if"]
