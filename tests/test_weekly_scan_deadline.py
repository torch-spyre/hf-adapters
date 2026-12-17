"""Deadline orchestration tests; run with pytest --noconftest, without Spyre."""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock
from urllib.request import Request

import pytest
import yaml

from tests.spyre.weekly_generation import weekly_test
from tests.spyre.weekly_generation.model_type import ModelType

_WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github/workflows/push-to-clickhouse.yaml"
)


def _step_script(job: str, name: str) -> str:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    for step in workflow["jobs"][job]["steps"]:
        if step.get("name") == name:
            script: str = step["run"]
            return script
    raise AssertionError(f"No step named {name!r} in {job!r}")


class _Clock(dt.datetime):
    current: ClassVar[dt.datetime] = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)

    @classmethod
    def now(cls: type[_Clock], tz: dt.tzinfo | None = None) -> dt.datetime:
        return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)


def _compute_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    created_at: str,
    *,
    now: str = "2026-01-01T00:00:00+00:00",
    event: str = "schedule",
) -> None:
    def metadata(request: Request, timeout: int) -> io.BytesIO:
        assert event == "schedule", "Manual scans must not query run metadata"
        assert (
            request.full_url
            == "https://api.github.com/repos/example/repo/actions/runs/123"
        )
        assert timeout == 30
        return io.BytesIO(json.dumps({"created_at": created_at}).encode())

    monkeypatch.setattr(_Clock, "current", dt.datetime.fromisoformat(now))
    monkeypatch.setattr(dt, "datetime", _Clock)
    monkeypatch.setattr("urllib.request.urlopen", metadata)
    for key, value in {
        "GITHUB_EVENT_NAME": event,
        "GITHUB_API_URL": "https://api.github.com",
        "GITHUB_REPOSITORY": "example/repo",
        "GITHUB_RUN_ID": "123",
        "GH_TOKEN": "test-token",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }.items():
        monkeypatch.setenv(key, value)
    script = _step_script("scan-preflight", "Compute scan deadline")
    # Execute the actual inline Python, including its output and expiry checks.
    source = script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    exec(compile(source, str(_WORKFLOW), "exec"), {})


@pytest.mark.parametrize(
    ("created_at", "expected"),
    [
        ("2026-11-07T22:00:00Z", "2026-11-09T13:40:00+00:00"),
        ("2026-07-04T22:00:00Z", "2026-07-06T12:40:00+00:00"),
        ("2026-11-08T03:30:00Z", "2026-11-09T13:40:00+00:00"),
        ("2026-10-31T22:00:00Z", "2026-11-02T13:40:00+00:00"),
        ("2026-03-07T22:00:00Z", "2026-03-09T12:40:00+00:00"),
        ("2026-11-09T15:00:00Z", "2026-11-09T13:40:00+00:00"),
    ],
)
def test_deadline_leaves_cleanup_time_before_monday(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, created_at: str, expected: str
) -> None:
    _compute_deadline(tmp_path, monkeypatch, created_at)
    assert (tmp_path / "output").read_text() == f"deadline={expected}\n"
    assert "Fleet cutoff:" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize(
    "now", ["2026-11-09T13:40:00+00:00", "2026-11-16T15:00:00+00:00"]
)
def test_expired_rerun_keeps_original_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, now: str
) -> None:
    with pytest.raises(SystemExit, match="already reached its deadline"):
        _compute_deadline(tmp_path, monkeypatch, "2026-11-07T22:00:00Z", now=now)
    assert (tmp_path / "output").read_text() == "deadline=2026-11-09T13:40:00+00:00\n"


def test_manual_scan_has_no_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _compute_deadline(tmp_path, monkeypatch, "unused", event="workflow_dispatch")
    assert (tmp_path / "output").read_text() == "deadline=\n"


@pytest.mark.parametrize("job", ["resolve-torch-spyre", "generate-matrix"])
@pytest.mark.parametrize(
    ("event", "deadline", "expected"),
    [
        ("schedule", "2026-11-09T13:39:59+00:00", 1),
        ("schedule", "2026-11-09T13:40:00+00:00", 1),
        ("schedule", "2026-11-09T13:40:01+00:00", 0),
        ("schedule", "", 1),
        ("workflow_dispatch", "", 0),
    ],
)
def test_downstream_jobs_recheck_cached_preflight_deadline(
    job: str, event: str, deadline: str, expected: int
) -> None:
    script = _step_script(job, "Check scan deadline")
    result = subprocess.run(
        ["bash", "-e", "-c", "date() { echo '2026-11-09T13:40:00+00:00'; }\n" + script],
        env={**os.environ, "GITHUB_EVENT_NAME": event, "DEADLINE": deadline},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, result.stdout + result.stderr


def test_the_final_link_requires_a_generated_snapshot() -> None:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    jobs: dict[str, Any] = workflow["jobs"]
    assert jobs["resolve-torch-spyre"]["needs"] == "scan-preflight"
    assert "scan-preflight" in jobs["generate-matrix"]["needs"]
    condition: str = jobs["link-artifact"]["if"]
    assert "!cancelled()" in condition
    assert "needs.generate-matrix.result == 'success'" in condition
    assert "needs.generate-matrix.outputs.snapshot_date != ''" in condition


def test_weekly_wheel_primer_uses_the_same_build_inputs_as_shards() -> None:
    workflow: dict[str, Any] = yaml.safe_load(_WORKFLOW.read_text())
    jobs: dict[str, Any] = workflow["jobs"]
    build_action = "./.github/actions/build-hf-adapters"
    primer: dict[str, Any] = next(
        step
        for step in jobs["resolve-torch-spyre"]["steps"]
        if step.get("uses") == build_action
    )
    assert primer["continue-on-error"] is True
    assert primer["env"]["TS_WHEEL_CACHE_ROLE"] == "prime"
    assert (
        primer["with"]["torch_spyre_sha"]
        == jobs["resolve-torch-spyre"]["outputs"]["torch_spyre_sha"]
    )
    assert primer["with"]["use_local_oot_framework"] == "true"

    for tier in ("x1", "x2", "x4"):
        shard: dict[str, Any] = next(
            step
            for step in jobs[f"weekly-model-scan-{tier}"]["steps"]
            if step.get("uses") == build_action
        )
        assert shard["with"] == {
            **primer["with"],
            "torch_spyre_sha": "${{ needs.resolve-torch-spyre.outputs.torch_spyre_sha }}",
        }


def _run_cancel_step(
    tmp_path: Path,
    *,
    list_fails: bool = False,
    cancel_failures: int = 0,
    run_1_status: str = "in_progress",
) -> subprocess.CompletedProcess[str]:
    """Run the real cancellation step against a fake ``gh``.

    *cancel_failures* is how many ``gh run cancel 1`` calls fail before one
    succeeds; *run_1_status* is what ``gh run view 1`` reports meanwhile
    (``unreachable`` makes that call fail too).
    """
    runs: list[dict[str, object]] = [
        {
            "databaseId": run_id,
            "status": status,
            "displayTitle": title,
            "createdAt": created,
        }
        for run_id, status, title, created in [
            (1, "in_progress", "Weekly model scan", "2026-11-07T22:00:00Z"),
            (2, "queued", "Weekly model scan", "2026-11-07T22:00:00Z"),
            (3, "completed", "Weekly model scan", "2026-11-07T22:00:00Z"),
            (4, "in_progress", "Weekly scan deadline", "2026-11-02T13:55:00Z"),
            (5, "in_progress", "Weekly model scan", "2026-11-14T22:00:00Z"),
            (123, "in_progress", "Weekly scan deadline", "2026-11-09T13:55:00Z"),
        ]
    ]
    # Fake only the network CLI (and sleep). Execute the real shell and jq logic.
    fake_gh = """
    sleep() { :; }
    gh() {
      case "$1 $2" in
        'run view')
          if [[ "$3" == "$GITHUB_RUN_ID" ]]; then echo '2026-11-09T13:55:00Z'
          elif [[ "$3" == 1 && "$RUN_1_STATUS" == unreachable ]]; then return 1
          elif [[ "$3" == 1 ]]; then echo "$RUN_1_STATUS"
          else echo in_progress; fi ;;
        'run list')
          [[ "$*" == *'--event schedule'* ]] || return 2
          [[ "$LIST_FAILS" == 'false' ]] || return 1
          printf '%s' "$RUNS_JSON" ;;
        'run cancel')
          echo "$3" >> "$ATTEMPT_LOG"
          if [[ "$3" == 1 ]] && (( $(grep -cx 1 "$ATTEMPT_LOG") <= CANCEL_FAILURES )); then
            return 1
          fi
          echo "$3" >> "$CANCEL_LOG" ;;
        *) return 2 ;;
      esac
    }
    """
    script = _step_script("cancel-weekly-scan", "Cancel unfinished scheduled scans")
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", fake_gh + script],
        env={
            **os.environ,
            "GITHUB_RUN_ID": "123",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "example/repo",
            "RUNS_JSON": json.dumps(runs),
            "CANCEL_LOG": str(tmp_path / "cancelled"),
            "ATTEMPT_LOG": str(tmp_path / "attempts"),
            "LIST_FAILS": str(list_fails).lower(),
            "CANCEL_FAILURES": str(cancel_failures),
            "RUN_1_STATUS": run_1_status,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


@pytest.mark.parametrize("list_fails", [False, True])
def test_cancellation_selects_only_older_unfinished_scans(
    tmp_path: Path, list_fails: bool
) -> None:
    result = _run_cancel_step(tmp_path, list_fails=list_fails)
    if list_fails:
        assert result.returncode != 0
        assert not (tmp_path / "cancelled").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert _lines(tmp_path / "cancelled") == ["1", "2"]


@pytest.mark.parametrize("run_1_status", ["in_progress", "unreachable"])
def test_failed_cancellation_does_not_skip_later_runs(
    tmp_path: Path, run_1_status: str
) -> None:
    result = _run_cancel_step(tmp_path, cancel_failures=99, run_1_status=run_1_status)
    assert result.returncode == 1
    # Run 1 was retried three times, and run 2 was still cancelled after it.
    assert _lines(tmp_path / "attempts") == ["1", "1", "1", "2"]
    assert _lines(tmp_path / "cancelled") == ["2"]
    assert "Could not cancel run 1" in result.stdout
    assert "Could not cancel**: [1]" in (tmp_path / "summary").read_text()


def test_transient_cancellation_failure_is_retried(tmp_path: Path) -> None:
    result = _run_cancel_step(tmp_path, cancel_failures=1)
    assert result.returncode == 0, result.stderr
    assert _lines(tmp_path / "cancelled") == ["1", "2"]


def test_run_finishing_before_cancellation_is_not_a_failure(tmp_path: Path) -> None:
    result = _run_cancel_step(tmp_path, cancel_failures=99, run_1_status="completed")
    assert result.returncode == 0, result.stderr
    assert _lines(tmp_path / "attempts") == ["1", "2"]
    assert "Already finished: [1]" in (tmp_path / "summary").read_text()


@pytest.fixture
def scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Mock, Mock]:
    models = tmp_path / "models.json"
    models.write_text(
        json.dumps(
            [
                {"model_id": "org/a", "curated": False},
                {"model_id": "org/b", "curated": False},
            ]
        )
    )
    sink = Mock()
    sink.get_models_at_snapshot_date.return_value = set()
    context = Mock()
    monkeypatch.setattr(weekly_test, "create_sink", Mock(return_value=sink))
    monkeypatch.setattr(weekly_test, "_get_adapter_dates", Mock(return_value={}))
    monkeypatch.setattr(weekly_test, "GENERATIVE_NUMBER_OF_MODEL_PER_PROCESS", 1)
    monkeypatch.setattr(
        weekly_test.multiprocessing, "get_context", Mock(return_value=context)
    )
    return models, sink, context


def _run_scan(models: Path, deadline: dt.datetime | None) -> None:
    weekly_test.main(
        model_type=ModelType.GENERATIVE,
        model_list_file=models,
        write_to_csv=None,
        fetch=False,
        top_k_downloads=0,
        top_k_trending=0,
        max_params=0,
        snapshot_date=dt.date(2026, 11, 7),
        deadline=deadline,
    )


def test_expired_shard_does_not_open_sink_or_start_worker(
    scan: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    models, sink, context = scan
    monkeypatch.setattr(weekly_test, "_seconds_until", Mock(return_value=0))
    with pytest.raises(
        weekly_test.DeadlineBeforeStartupError, match="before shard startup"
    ):
        _run_scan(models, dt.datetime.now(dt.timezone.utc))
    context.Process.assert_not_called()
    assert not sink.mock_calls


def test_mid_batch_deadline_terminates_worker_without_false_verdicts(
    scan: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    models, sink, context = scan
    worker: Mock = context.Process.return_value
    worker.is_alive.side_effect = [True, False]
    monkeypatch.setattr(
        weekly_test, "_seconds_until", Mock(side_effect=[100, 100, 0, 0])
    )
    with pytest.raises(weekly_test.DeadlineReachedError, match="during batch 1/2"):
        _run_scan(models, dt.datetime.now(dt.timezone.utc))
    worker.terminate.assert_called_once()
    worker.kill.assert_not_called()
    sink.add_entry.assert_not_called()
    sink.close.assert_called_once()


def test_deadline_bounded_join_ignores_a_backwards_clock(
    scan: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clock stepped back after the join must not turn a deadline stop into
    permanent worker_timeout rows."""
    models, sink, context = scan
    worker: Mock = context.Process.return_value
    worker.is_alive.side_effect = [True, False]
    # Startup, pre-batch, pre-join (deadline reached); then, were the clock read
    # again after the join, it would report 5 s left.
    monkeypatch.setattr(
        weekly_test, "_seconds_until", Mock(side_effect=[100, 100, 0, 5])
    )
    with pytest.raises(weekly_test.DeadlineReachedError, match="during batch 1/2"):
        _run_scan(models, dt.datetime.now(dt.timezone.utc))
    assert worker.join.call_args_list[0].kwargs == {"timeout": 0.0}
    worker.terminate.assert_called_once()
    sink.add_entry.assert_not_called()


def test_batch_timeout_before_deadline_still_records_worker_timeout(
    scan: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    models, sink, context = scan
    worker: Mock = context.Process.return_value
    # Per batch: alive after join, alive at the timeout guard, dead after SIGTERM.
    worker.is_alive.side_effect = [True, True, False] * 2
    monkeypatch.setattr(weekly_test, "_seconds_until", Mock(return_value=10**6))
    _run_scan(models, dt.datetime.now(dt.timezone.utc))
    worker.join.assert_any_call(
        timeout=float(weekly_test._WORKER_TIMEOUT_SECONDS_PER_MODEL)
    )
    assert sink.add_entry.call_count == 2
    assert all(
        call.kwargs["failure_category"] == weekly_test.FAILURE_CATEGORY_WORKER_TIMEOUT
        for call in sink.add_entry.call_args_list
    )


@pytest.mark.parametrize("has_deadline", [True, False])
def test_completed_batches_are_flushed(
    scan: tuple[Path, Mock, Mock], monkeypatch: pytest.MonkeyPatch, has_deadline: bool
) -> None:
    models, sink, context = scan
    context.Process.return_value.is_alive.return_value = False
    context.SimpleQueue.return_value.empty.return_value = False
    context.SimpleQueue.return_value.get.return_value = [
        {
            "model_name": "org/a",
            "config_class": "LlamaConfig",
            "adapter_name": "hf_llama",
            "added_date": None,
            "snapshot_date": dt.date(2026, 11, 7),
            "verified_on_cpu": True,
            "verified_on_gpu": False,
            "verified_on_spyre": True,
            "curated": False,
            "num_downloads": 0,
            "family": "llama",
            "architecture": "LlamaForCausalLM",
            "parameters_number": 1,
        }
    ]
    if has_deadline:
        monkeypatch.setattr(
            weekly_test, "_seconds_until", Mock(side_effect=[100, 100, 100, 0])
        )
        with pytest.raises(weekly_test.DeadlineReachedError, match="before batch 2/2"):
            _run_scan(models, dt.datetime.now(dt.timezone.utc))
    else:
        _run_scan(models, None)
    expected_batches = 1 if has_deadline else 2
    assert sink.add_entry.call_count == expected_batches
    assert sink.flush.call_count == expected_batches
    sink.close.assert_called_once()


def test_unresponsive_worker_is_killed() -> None:
    worker = Mock()
    worker.is_alive.return_value = True
    weekly_test._stop_worker(worker)
    worker.terminate.assert_called_once()
    worker.kill.assert_called_once()


def test_deadline_stop_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    weekly_test._report_deadline_stop(
        weekly_test.DeadlineReachedError("stopped during batch 2/3")
    )
    assert "stopped during batch 2/3" in summary.read_text()
    assert "Previously flushed batches are preserved" in summary.read_text()


def test_naive_deadline_is_rejected() -> None:
    with pytest.raises(
        weekly_test.argparse.ArgumentTypeError, match="must include a timezone"
    ):
        weekly_test._parse_deadline("2026-11-09T14:00:00")


@pytest.mark.parametrize(
    ("error_type", "run_attempt", "expected"),
    [
        # A re-run that starts after the deadline scans nothing: fail it.
        (weekly_test.DeadlineBeforeStartupError, "2", 1),
        # The original attempt (or a local run with no GHA env) stays green.
        (weekly_test.DeadlineBeforeStartupError, "1", 0),
        (weekly_test.DeadlineBeforeStartupError, None, 0),
        # A re-run stopped mid-scan did real work before the deadline.
        (weekly_test.DeadlineReachedError, "2", 0),
    ],
)
def test_rerun_after_deadline_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error_type: type[weekly_test.DeadlineReachedError],
    run_attempt: str | None,
    expected: int,
) -> None:
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    if run_attempt is None:
        monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)
    else:
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", run_attempt)
    assert weekly_test._deadline_stop_exit_code(error_type("stopped")) == expected
    assert ("::error" in capsys.readouterr().out) == bool(expected)
    assert "stopped" in (tmp_path / "summary").read_text()
