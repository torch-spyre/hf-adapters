"""Exercise aggregate Make dispatch without running hardware tests or inference."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def run_make(tmp_path, monkeypatch):
    calls_path = tmp_path / "calls.jsonl"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, os, sys\n"
        "with open(os.environ['QUALITY_MAKE_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(7 if ('quality' if sys.argv[1] == 'bench-quality' else 'suite') == os.environ.get('QUALITY_MAKE_FAIL') else 0)\n"
    )
    monkeypatch.setenv("QUALITY_MAKE_CALLS", str(calls_path))
    for name in ("TEST_TYPE", "MAKEFLAGS", "MFLAGS", "QUALITY_MAKE_FAIL"):
        monkeypatch.delenv(name, raising=False)

    def run(*args):
        calls_path.unlink(missing_ok=True)
        # Integration invokes pytest directly; the other tiers use recursive Make.
        probe_cmd = shlex.join([sys.executable, str(probe)])
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-s",
                "tests",
                f"MAKE={probe_cmd}",
                f"PYTEST={probe_cmd}",
                f"PYTHON={shlex.quote(sys.executable)}",
                f"RESULTS_DIR={tmp_path / 'results with spaces'}",
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
        return result, [call for call in calls if call[0] == "bench-quality"]

    return run


@pytest.mark.parametrize(
    "tier, expected",
    [
        (None, 0),
        ("", 0),
        ("regression", 0),
        ("trunk", 0),
        ("quality", 1),
        ("smoke quality", 1),
        ("unit", 0),
        ("integration", 0),
    ],
)
def test_quality_runs_only_when_selected(run_make, tier, expected):
    result, quality = run_make(*([] if tier is None else [f"TEST_TYPE={tier}"]))
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(quality) == expected
    if quality:
        assert "MODEL_PATH=" in quality[0]


def test_quality_forwards_models_and_results(run_make, tmp_path):
    models = "ibm-granite/granite-4.1-8b Qwen/Qwen3-8B"
    result, quality = run_make("TEST_TYPE=quality", f"MODEL_PATH={models}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert quality == [
        [
            "bench-quality",
            f"MODEL_PATH={models}",
            f"BENCH_RESULTS_DIR={tmp_path / 'results with spaces' / 'quality'}",
        ]
    ]


@pytest.mark.parametrize("failure", ["quality", "suite"])
def test_explicit_suites_report_failures_and_still_attempt_quality(
    run_make, monkeypatch, failure
):
    monkeypatch.setenv("QUALITY_MAKE_FAIL", failure)
    result, quality = run_make("TEST_TYPE=smoke quality")
    assert result.returncode != 0
    assert len(quality) == 1
