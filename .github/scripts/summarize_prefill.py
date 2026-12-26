#!/usr/bin/env python3
"""Render one model's full-model Spyre benchmark report and setup timings as Markdown.

spyre-perf-suite always measures both the full model and a one-block slice;
only the full-model sections are reported here.
"""

import argparse
import math
import re
from collections.abc import Iterator
from pathlib import Path
from statistics import median

# The suite also emits one_block sections; they are skipped, never mixed in.
_REPORTED_BLOCK: str = "full_model"
# spyre-perf-suite --hf-mode values this workflow runs. decode is left out: the
# suite times a whole generate() there, duplicating full_model. Only prefill
# requires the loading and warmup rows.
MODES: tuple[str, ...] = ("prefill", "full_model")
_NOT_REPORTED = "not reported"
BENCHMARK_METRICS = (
    ("wall_clock_ms.mean_ms", "End-to-end wall clock"),
    ("spyre_ms.mean_ms", "Spyre device"),
    ("kernel_ms.mean_ms", "Kernel execution"),
    ("memory_transfer_ms.mean_ms", "Memory transfer"),
    ("runtime_launch_ms.mean_ms", "Runtime launch"),
    ("compile_ms.mean_ms", "Compilation during measurement"),
)
_MODEL_NAMES = {
    "ibm-granite/granite-4.1-8b": "Granite 4.1 8B",
    "mistralai/Ministral-3-14B-Instruct-2512": "Ministral 3 14B Instruct",
    "google/gemma-4-26B-A4B-it": "Gemma 4 26B-A4B",
}
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
Timings = dict[str, float]


def _milliseconds(value: str, scale: float = 1.0) -> float:
    result = float(value) * scale
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid timing value: {value}")
    return result


def parse_report(report: str) -> Timings:
    """Read the torch-spyre mean column from the full-model report section."""
    timings: Timings = {}
    keys: set[str] = {key for key, _ in BENCHMARK_METRICS}
    in_full_model: bool = False
    for raw_line in _ANSI.sub("", report).splitlines():
        line: str = raw_line.strip()
        if line.startswith("Granite Config:"):
            match: re.Match[str] | None = re.search(
                r"_(full_model|one_block)(?:_|$)", line
            )
            in_full_model = match is not None and match.group(1) == _REPORTED_BLOCK
            continue
        fields: list[str] = line.split()
        if in_full_model and fields and fields[0] in keys:
            key: str = fields[0]
            if len(fields) < 2 or key in timings:
                raise ValueError(
                    f"Missing or duplicate report value: {_REPORTED_BLOCK}/{key}"
                )
            timings[key] = _milliseconds(fields[1])
    return timings


def parse_setup_timings(benchmark_log: str) -> Timings:
    """Convert full-model loading seconds to ms and total its warmup iterations."""
    timings: Timings = {}
    warmups: list[float] = []
    expected_warmups: int | None = None
    in_full_model: bool = False
    in_warmup = False
    for raw_line in _ANSI.sub("", benchmark_log).splitlines():
        line = raw_line.strip()
        if line.startswith("Block:"):
            label: str = line.split(":", 1)[1].strip()
            in_full_model = label == "full_blocks"
            in_warmup = False
            continue
        if not in_full_model:
            continue
        load = re.fullmatch(r"Load time:\s*(\S+)s", line)
        start = re.fullmatch(r"Running (\d+) warmup iterations\.\.\.", line)
        timing = re.fullmatch(
            r"\[SPYRE-PERF-SUITE\] E2E timing information:\s*(\S+?)\s*ms", line
        )
        if load:
            if "load_ms" in timings:
                raise ValueError(f"Duplicate load time: {_REPORTED_BLOCK}")
            timings["load_ms"] = _milliseconds(load.group(1), 1000)
        elif start:
            expected_warmups = int(start.group(1))
            in_warmup = True
        elif line == "Warmup complete" or re.fullmatch(
            r"Running \d+ benchmark iterations\.\.\.", line
        ):
            in_warmup = False
        elif in_warmup and timing:
            warmups.append(_milliseconds(timing.group(1)))

    if expected_warmups is not None:
        if len(warmups) != expected_warmups:
            raise ValueError(f"Incomplete warmup timings for {_REPORTED_BLOCK}")
        timings["warmup_ms"] = sum(warmups)
    return timings


def full_model_log(benchmark_log: str) -> Iterator[str]:
    in_full_model = False
    for raw_line in _ANSI.sub("", benchmark_log).splitlines():
        line = raw_line.strip()
        if line.startswith("Block:"):
            in_full_model = line.split(":", 1)[1].strip() == "full_blocks"
        elif in_full_model:
            yield line


def parse_request_samples(benchmark_log: str) -> list[float]:
    """Read indexed measured requests, never warmups or one-block requests."""
    samples: list[float] = []
    expected: int | None = None
    precise: float | None = None
    for line in full_model_log(benchmark_log):
        if start := re.fullmatch(r"Running (\d+) benchmark iterations\.\.\.", line):
            expected = int(start.group(1))
        elif expected is not None:
            if sample := re.fullmatch(r"Iteration (\d+)/(\d+):\s*(\S+?)\s*ms", line):
                if int(sample[1]) != len(samples) + 1 or int(sample[2]) != expected:
                    return []
                rounded = _milliseconds(sample[3])
                samples.append(
                    precise
                    if precise is not None and abs(precise - rounded) <= 0.005001
                    else rounded
                )
            if timing := re.fullmatch(
                r"\[SPYRE-PERF-SUITE\] E2E timing information:\s*(\S+?)\s*ms", line
            ):
                precise = _milliseconds(timing[1])
            else:
                precise = None
    return samples if len(samples) == expected else []


def fixed_output_tokens(benchmark_log: str) -> int | None:
    """Return the batch output count only when the suite guarantees its budget."""
    batch: int | None = None
    budget: int | None = None
    fixed = False
    for line in full_model_log(benchmark_log):
        if match := re.fullmatch(r"Batch size: ([1-9][0-9]*)", line):
            batch = int(match[1])
        elif match := re.fullmatch(r"Generate budget: ([1-9][0-9]*)", line):
            budget = int(match[1])
        elif line == "Sampling: greedy, min_new_tokens=max_new_tokens":
            fixed = True
    if fixed and batch is not None and budget is not None:
        return batch * budget
    return None


def render_summary(
    model: str,
    report: str,
    benchmark_log: str,
    mode: str = "prefill",
    config: str | None = None,
) -> str:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    timings: Timings = parse_report(report)
    setup: Timings = parse_setup_timings(benchmark_log)
    setup_rows: tuple[tuple[str, str], ...] = (
        ("load_ms", "Model loading — excluded"),
        ("warmup_ms", "Warmup — excluded"),
    )
    # Benchmark metrics are always required; setup timings only for prefill.
    required: tuple[tuple[str, str], ...] = (
        (*BENCHMARK_METRICS, *setup_rows) if mode == "prefill" else BENCHMARK_METRICS
    )
    timings.update(setup)
    missing: list[str] = [key for key, _ in required if key not in timings]
    if missing:
        raise ValueError(f"Missing timings for {_REPORTED_BLOCK}: {', '.join(missing)}")

    heading: str = f"### {_MODEL_NAMES.get(model, model)}"
    if mode != "prefill":
        heading += f" — {mode}"
    lines: list[str] = [heading, ""]
    if config:
        lines += [
            f"Mode `{mode}`, config `{config}` (batch, prompt length, new tokens).",
            "",
        ]
    lines += [
        "All values are in **ms**. Benchmark timings are means over measured "
        "iterations; model loading and total warmup time are excluded.",
        "",
        "| Measure | Full model |",
        "|---|---:|",
    ]
    for key, label in (*BENCHMARK_METRICS, *setup_rows):
        value: str = _NOT_REPORTED
        if key in timings:
            value = f"{timings[key]:,.3f}"
            if key == "load_ms":
                value = value.rstrip("0").rstrip(".")
        lines.append(f"| {label} | {value} |")

    samples = parse_request_samples(benchmark_log)
    lines.append("")
    if samples:
        lines.append(
            f"Measured requests: **{len(samples)}**. Wall clock median: "
            f"**{median(samples):,.3f} ms** (range {min(samples):,.3f}–"
            f"{max(samples):,.3f} ms)."
        )
    else:
        lines.append(
            "Measured-request median and range: not reported by the suite log."
        )
    if mode == "prefill":
        lines.append("One-token request latency is a TTFT proxy, not streaming TTFT.")
    else:
        tokens = fixed_output_tokens(benchmark_log)
        wall_time_ms = timings["wall_clock_ms.mean_ms"]
        if tokens is not None and wall_time_ms > 0:
            lines.append(
                f"End-to-end throughput (batch total): **{tokens * 1000 / wall_time_ms:,.1f} "
                f"output tokens/s**, using {tokens:,} output tokens per request."
            )
        else:
            lines.append(
                "Output throughput: not reported (requires a fixed output count and positive wall time)."
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--summary-file", type=Path)
    parser.add_argument("--mode", choices=MODES, default="prefill")
    parser.add_argument("--config", help="The --hf-config value, shown in the summary.")
    args = parser.parse_args()
    try:
        summary = render_summary(
            args.model,
            args.report.read_text(encoding="utf-8"),
            args.log.read_text(encoding="utf-8"),
            args.mode,
            args.config,
        )
        if args.summary_file is not None:
            with args.summary_file.open("a", encoding="utf-8") as output:
                output.write(summary + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(summary)


if __name__ == "__main__":
    main()
