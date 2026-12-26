#!/usr/bin/env python3
"""Summarize the outermost torch-spyre timings of a single-prompt trace."""

import argparse
import math
import re
from pathlib import Path
from statistics import median


def parse_steps(report: str, decode_steps: int) -> tuple[float, list[float]]:
    if decode_steps < 1:
        raise ValueError("Expected at least one ITL step")
    sections = re.split(
        r"per-step breakdown \(time in (?:ms|msec)\)", report, maxsplit=1
    )
    if len(sections) != 2:
        raise ValueError("Missing per-step breakdown in milliseconds")
    body = sections[1]

    expected = ["ttft", *(f"itl_{step:04d}" for step in range(1, decode_steps + 1))]
    labels: list[str] = []
    timings: list[float] = []
    columns: list[str] = []
    for line in body.splitlines():
        fields = line.split()
        if not fields:
            if labels:
                break
            continue
        if fields[0] == "step":
            columns = fields
            if "torch-spyre" not in columns:
                raise ValueError("Missing torch-spyre column in trace report")
            continue
        if not columns or set(fields[0]) == {"-"}:
            continue
        if len(fields) != len(columns):
            raise ValueError(f"Malformed trace step: {fields[0]}")
        value = float(fields[columns.index("torch-spyre")])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid trace step time: {fields[0]}")
        labels.append(fields[0])
        timings.append(value)

    if labels != expected:
        raise ValueError(f"Expected one TTFT and {decode_steps} ordered ITL steps")
    return timings[0], timings[1:]


def render_summary(model: str, report: str, decode_steps: int) -> str:
    ttft, itl = parse_steps(report, decode_steps)
    return (
        f"### {model} — TTFT/ITL trace\n\n"
        "Single-card trace pilot: one fixed short prompt, batch 1. Times are "
        "outermost `torch-spyre` trace regions, not client-observed streaming "
        "latency or repeated-request statistics.\n\n"
        "| Measure | Trace time |\n"
        "|---|---:|\n"
        f"| TTFT (prefill + first token) | {ttft:,.3f} ms |\n"
        f"| ITL median ({len(itl)} token steps) | {median(itl):,.3f} ms |\n"
        f"| ITL range | {min(itl):,.3f}–{max(itl):,.3f} ms |\n\n"
        "See `decode_trace_report.txt` in the adapter artifact for every token step.\n\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--decode-steps", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--summary-file", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = render_summary(
            args.model, args.report.read_text(encoding="utf-8"), args.decode_steps
        )
        with args.summary_file.open("a", encoding="utf-8") as output:
            output.write(summary)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(summary, end="")


if __name__ == "__main__":
    main()
