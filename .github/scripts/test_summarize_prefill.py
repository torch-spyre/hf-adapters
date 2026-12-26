"""Check summary values, units, and warmup boundaries using recorded output."""

import subprocess
import sys
from pathlib import Path

import pytest
from summarize_prefill import parse_request_samples, parse_setup_timings, render_summary

_SCRIPT = Path(__file__).with_name("summarize_prefill.py")
_MODEL = "ibm-granite/granite-4.1-8b"

# Relevant lines from the successful three-model workflow run 44323251512.
_REPORT = """
Granite Config: granite-4.1-8b_bs1_pl512_prefill_only_full_model
Metric                                     tsp          sendnn tsp/sendnn
wall_clock_ms.mean_ms                  177.841             N/A        N/A
spyre_ms.mean_ms                       167.362             N/A        N/A
kernel_ms.mean_ms                      166.849             N/A        N/A
memory_transfer_ms.mean_ms               0.513             N/A        N/A
runtime_launch_ms.mean_ms                9.004             N/A        N/A
compile_ms.mean_ms                       0.000             N/A        N/A
Granite Config: granite-4.1-8b_bs1_pl512_prefill_only_one_block
wall_clock_ms.mean_ms                   18.713             N/A        N/A
spyre_ms.mean_ms                        10.923             N/A        N/A
kernel_ms.mean_ms                       10.732             N/A        N/A
memory_transfer_ms.mean_ms               0.191             N/A        N/A
runtime_launch_ms.mean_ms               10.136             N/A        N/A
compile_ms.mean_ms                       0.000             N/A        N/A
"""
_LOG = """
Block: full_blocks
  Load time: 13.53s
Running 1 warmup iterations...
[SPYRE-PERF-SUITE] E2E timing information: 70894.86502902582ms
  Warmup 1/1 complete
Warmup complete
Running 5 benchmark iterations...
[SPYRE-PERF-SUITE] E2E timing information: 178.608ms
[SPYRE-PERF-SUITE] E2E timing information: 178.126ms
Block: one_block
  Load time: 13.38s
Running 1 warmup iterations...
[SPYRE-PERF-SUITE] E2E timing information: 11738.838664023206ms
  Warmup 1/1 complete
Warmup complete
Running 5 benchmark iterations...
[SPYRE-PERF-SUITE] E2E timing information: 20.349ms
[SPYRE-PERF-SUITE] E2E timing information: 18.849ms
"""


def test_summary_matches_recorded_timings() -> None:
    summary = render_summary(_MODEL, _REPORT, _LOG)
    assert summary.startswith("### Granite 4.1 8B\n")
    assert "All values are in **ms**" in summary
    assert summary[summary.index("| Measure") :].split("\n\n", 1)[0].splitlines() == [
        "| Measure | Full model |",
        "|---|---:|",
        "| End-to-end wall clock | 177.841 |",
        "| Spyre device | 167.362 |",
        "| Kernel execution | 166.849 |",
        "| Memory transfer | 0.513 |",
        "| Runtime launch | 9.004 |",
        "| Compilation during measurement | 0.000 |",
        "| Model loading — excluded | 13,530 |",
        "| Warmup — excluded | 70,894.865 |",
    ]


@pytest.mark.parametrize(
    ("model", "name"),
    [
        ("mistralai/Ministral-3-14B-Instruct-2512", "Ministral 3 14B Instruct"),
        ("google/gemma-4-26B-A4B-it", "Gemma 4 26B-A4B"),
        ("org/new-model", "org/new-model"),
    ],
)
def test_other_model_report_names_and_titles(model: str, name: str) -> None:
    prefix = model.rsplit("/", 1)[-1]
    report = (
        _REPORT.replace(
            "granite-4.1-8b_bs1_pl512_prefill_only_", f"{prefix}_prefill-mode_"
        )
        .replace("full_model\n", "full_model_torch-spyre\n")
        .replace("one_block\n", "one_block_torch-spyre\n")
    )
    summary = render_summary(model, report, _LOG)
    assert summary.startswith(f"### {name}\n")
    assert "| End-to-end wall clock | 177.841 |" in summary


def test_warmup_total_excludes_benchmark_iterations() -> None:
    log = """
Block: full_blocks
Load time: 2.5s
Running 2 warmup iterations...
[SPYRE-PERF-SUITE] E2E timing information: 1000ms
[SPYRE-PERF-SUITE] E2E timing information: 200ms
Warmup complete
Running 5 benchmark iterations...
[SPYRE-PERF-SUITE] E2E timing information: 123ms
"""
    assert parse_setup_timings(log) == {
        "load_ms": 2500,
        "warmup_ms": 1200,
    }


def test_missing_metric_does_not_turn_into_zero() -> None:
    report = _REPORT.replace("compile_ms.mean_ms", "different_metric")
    with pytest.raises(ValueError, match="Missing timings.*compile_ms.mean_ms"):
        render_summary(_MODEL, report, _LOG)


def test_missing_setup_timing_does_not_turn_into_zero() -> None:
    with pytest.raises(ValueError, match="Missing timings.*load_ms"):
        render_summary(_MODEL, _REPORT, _LOG.replace("Load time:", "Other:"))


def test_incomplete_warmup_fails() -> None:
    log = _LOG.replace("Running 1 warmup", "Running 2 warmup")
    with pytest.raises(ValueError, match="Incomplete warmup"):
        render_summary(_MODEL, _REPORT, log)


@pytest.mark.parametrize("invalid", ["nan", "inf", "-1", "N/A"])
def test_invalid_report_values_fail(invalid: str) -> None:
    with pytest.raises(ValueError):
        render_summary(_MODEL, _REPORT.replace("177.841", invalid), _LOG)


def test_multiple_reports_are_not_silently_combined() -> None:
    with pytest.raises(ValueError, match="duplicate report value"):
        render_summary(_MODEL, _REPORT + _REPORT, _LOG)


def test_ansi_colors_are_ignored() -> None:
    report = _REPORT.replace("177.841", "\x1b[32m177.841\x1b[0m")
    assert render_summary(_MODEL, report, _LOG) == render_summary(_MODEL, _REPORT, _LOG)


def test_cli_prints_and_appends_the_same_summary(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    report.write_text(_REPORT, encoding="utf-8")
    log = tmp_path / "benchmark.log"
    log.write_text(_LOG, encoding="utf-8")
    summary_file = tmp_path / "summary.md"
    summary_file.write_text("Existing summary\n\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--model",
            _MODEL,
            "--report",
            str(report),
            "--log",
            str(log),
            "--summary-file",
            str(summary_file),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert summary_file.read_text(encoding="utf-8") == (
        "Existing summary\n\n" + result.stdout
    )
    assert "| Warmup — excluded | 70,894.865 |" in result.stdout


# Section names as the CI suite build writes them for --hf-mode full_model.
_FULL_MODE_REPORT: str = _REPORT.replace(
    "granite-4.1-8b_bs1_pl512_prefill_only_", "granite-4.1-8b_bs1_pl512_generate_"
)


def test_measured_requests_exclude_warmup_and_the_one_block_run() -> None:
    log = """
Block: full_blocks
Running 1 warmup iterations...
[SPYRE-PERF-SUITE] E2E timing information: 900ms
Running 3 benchmark iterations...
[SPYRE-PERF-SUITE] E2E timing information: 110.123ms
Iteration 1/3: 110.12ms
Iteration 2/3: 150.00ms
Iteration 3/3: 110.33ms
Block: one_block
Running 1 benchmark iterations...
Iteration 1/1: 19.00ms
"""
    assert parse_request_samples(log) == [110.123, 150, 110.33]
    summary = render_summary(_MODEL, _FULL_MODE_REPORT, log, "full_model")
    assert "Measured requests: **3**" in summary
    assert "**110.330 ms** (range 110.123–150.000 ms)" in summary


def test_incomplete_samples_are_not_reported_as_a_distribution() -> None:
    log = "Block: full_blocks\nRunning 5 benchmark iterations...\nIteration 1/5: 20ms"
    assert parse_request_samples(log) == []


def test_throughput_requires_a_guaranteed_output_count() -> None:
    log = "Block: full_blocks\nBatch size: 4\nGenerate budget: 32\n"
    assert "requires a fixed output count" in render_summary(
        _MODEL, _FULL_MODE_REPORT, log, "full_model", "4 512 32"
    )
    summary = render_summary(
        _MODEL,
        _FULL_MODE_REPORT,
        log + "Sampling: greedy, min_new_tokens=max_new_tokens\n",
        "full_model",
        "4 512 32",
    )
    assert "**719.7 output tokens/s**, using 128 output tokens per request" in summary


def test_full_mode_shows_missing_setup_timings_as_not_reported() -> None:
    summary: str = render_summary(
        _MODEL, _FULL_MODE_REPORT, "", "full_model", "1 512 5"
    )
    assert summary.startswith("### Granite 4.1 8B — full_model\n")
    assert "Mode `full_model`, config `1 512 5`" in summary
    assert "| End-to-end wall clock | 177.841 |" in summary
    assert "| Model loading — excluded | not reported |" in summary
    assert "| Warmup — excluded | not reported |" in summary


def test_full_mode_keeps_setup_timings_when_present() -> None:
    summary: str = render_summary(_MODEL, _FULL_MODE_REPORT, _LOG, "full_model")
    assert "| Model loading — excluded | 13,530 |" in summary


def test_full_mode_still_requires_benchmark_metrics() -> None:
    report: str = _FULL_MODE_REPORT.replace("compile_ms.mean_ms", "different_metric")
    with pytest.raises(ValueError, match="Missing timings.*compile_ms.mean_ms"):
        render_summary(_MODEL, report, "", "full_model")


def test_decode_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown mode 'decode'"):
        render_summary(_MODEL, _REPORT, _LOG, "decode")


def test_unknown_mode_fails() -> None:
    with pytest.raises(ValueError, match="Unknown mode"):
        render_summary(_MODEL, _REPORT, _LOG, "train")


def test_one_block_values_are_not_reported() -> None:
    summary: str = render_summary(_MODEL, _REPORT, _LOG)
    assert "One block" not in summary
    for one_block_value in ("18.713", "10.923", "13,380", "11,738.839"):
        assert one_block_value not in summary


def test_one_block_sections_do_not_affect_the_summary() -> None:
    # An unparseable one-block value would raise if one-block rows were read.
    broken_one_block: str = _REPORT.replace("18.713", "N/A")
    one_block_start: int = _LOG.index("Block: one_block")
    log_without_one_block: str = _LOG[:one_block_start]
    expected: str = render_summary(_MODEL, _REPORT, _LOG)
    assert render_summary(_MODEL, broken_one_block, _LOG) == expected
    assert render_summary(_MODEL, _REPORT, log_without_one_block) == expected
