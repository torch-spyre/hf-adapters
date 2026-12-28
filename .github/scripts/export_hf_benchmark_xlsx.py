#!/usr/bin/env python3
"""Export one PR #792 workflow run (or its downloaded artifacts) to Excel."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from native_benchmark import MEASUREMENT, read_result
from summarize_decode_trace import parse_steps
from summarize_prefill import (
    BENCHMARK_METRICS,
    MODES,
    fixed_output_tokens,
    parse_report,
    parse_request_samples,
    parse_setup_timings,
)

Cell = str | float | int | None
Row = list[Cell]
Tables = dict[str, list[Row]]

_ARTIFACT = re.compile(r"hf-benchmarks-(.+)-attempt-([1-9][0-9]*)")
_RUNTIME = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
_TRACE_MODE = "Token trace"
_CONFIG_HEADER = ("Checkpoint", "Mode", "Batch", "Prompt tokens", "Max new tokens")
_TIMING_HEADER = tuple(f"{label} (ms)" for _, label in BENCHMARK_METRICS)
_BENCHMARK_HEADER: list[str] = [
    *_CONFIG_HEADER,
    "Report status",
    _TIMING_HEADER[0],
    "TTFT (ms)",
    "ITL median (ms)",
    "Prompt",
    *_TIMING_HEADER[1:],
    "Requests",
    "Wall median (ms)",
    "Wall min (ms)",
    "Wall max (ms)",
    "Output tokens/s",
    "Load (ms)",
    "Warmup (ms)",
    "Trace warmups",
    "Requested ITL steps",
    "ITL mean (ms)",
    "ITL min (ms)",
    "ITL max (ms)",
    "Measured ITLs",
    "Artifact case",
    "Notes",
    "Measurement",
]


def read_fields(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator and value.strip():
            fields[key.strip()] = value.strip()
    return fields


def selected_artifacts(root: Path) -> dict[str, tuple[int, Path]]:
    """Keep the latest available *whole artifact* for each adapter."""
    selected: dict[str, tuple[int, Path]] = {}
    paths = [root] if _ARTIFACT.fullmatch(root.name) else sorted(root.iterdir())
    for path in paths:
        match = _ARTIFACT.fullmatch(path.name)
        if match is not None and path.is_dir():
            adapter, attempt_text = match.groups()
            attempt = int(attempt_text)
            if adapter not in selected or attempt > selected[adapter][0]:
                selected[adapter] = (attempt, path)
    return selected


def add_request_case(
    tables: Tables, artifact: Path, path: Path, model: str, mode: str, config: str
) -> None:
    parts = config.split()
    if len(parts) != 3 or any(not part.isdecimal() or int(part) < 1 for part in parts):
        raise ValueError(f"{path}: expected batch, prompt length and output budget")
    batch, prompt, output = map(int, parts)
    key: Row = [model, mode, batch, prompt, output]
    issues: list[str] = []
    log_path = path / "benchmark.log"
    log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    timings: dict[str, float] = {}
    report = path / "report_hf.txt"
    if report.is_file():
        try:
            timings = parse_report(report.read_text(encoding="utf-8"))
        except ValueError as error:
            issues.append(str(error))
        if any(metric not in timings for metric, _ in BENCHMARK_METRICS):
            issues.append("Full-model timing report is incomplete")
    else:
        issues.append("Full-model timing report is missing")
    try:
        timings.update(parse_setup_timings(log))
    except ValueError as error:
        issues.append(str(error))
    samples: list[float] = []
    try:
        samples = parse_request_samples(log)
    except ValueError as error:
        issues.append(str(error))
    wall_ms = timings.get("wall_clock_ms.mean_ms")
    tokens = fixed_output_tokens(log) if mode == "full_model" else None
    throughput = 1000 * tokens / wall_ms if tokens and wall_ms and wall_ms > 0 else None
    row: dict[str, Cell] = {
        **dict(zip(_CONFIG_HEADER, key, strict=True)),
        **{
            heading: timings.get(metric)
            for heading, (metric, _) in zip(
                _TIMING_HEADER, BENCHMARK_METRICS, strict=True
            )
        },
        "Report status": "Incomplete" if issues else "Available",
        "Requests": len(samples) if samples else None,
        "Wall median (ms)": median(samples) if samples else None,
        "Wall min (ms)": min(samples) if samples else None,
        "Wall max (ms)": max(samples) if samples else None,
        "Output tokens/s": throughput,
        "Load (ms)": timings.get("load_ms"),
        "Warmup (ms)": timings.get("warmup_ms"),
        "Artifact case": f"{artifact.name}/{path.name}",
        "Notes": "; ".join(issues) if issues else None,
    }
    tables["Benchmark details"].append(
        [row.get(column) for column in _BENCHMARK_HEADER]
    )
    tables["Iterations"].extend(
        [*key, index, sample, f"{artifact.name}/{path.name}", None]
        for index, sample in enumerate(samples, 1)
    )


def add_native_request_case(
    tables: Tables, artifact: Path, path: Path, model: str, mode: str, config: str
) -> None:
    budget = 1 if mode == "prefill" else 32
    if config.split() != ["1", "512", str(budget)]:
        raise ValueError(f"Unexpected native benchmark shape: {mode} {config}")
    key: Row = [model, mode, 1, 512, budget]
    source = f"{artifact.name}/{path.name}"
    row: dict[str, Cell] = {
        **dict(zip(_CONFIG_HEADER, key, strict=True)),
        "Measurement": MEASUREMENT,
        "Artifact case": source,
        "Report status": "Available",
    }
    try:
        wall, ttft = read_result(path / "result.json", budget)
    except (OSError, ValueError) as error:
        row.update({"Report status": "Incomplete", "Notes": str(error)})
    else:
        row.update(
            {
                _TIMING_HEADER[0]: mean(wall),
                "Requests": len(wall),
                "Wall median (ms)": median(wall),
                "Wall min (ms)": min(wall),
                "Wall max (ms)": max(wall),
                "TTFT (ms)": median(ttft) if mode == "full_model" else None,
            }
        )
        tables["Iterations"].extend(
            [*key, index, latency, source, first if mode == "full_model" else None]
            for index, (latency, first) in enumerate(zip(wall, ttft, strict=True), 1)
        )
    tables["Benchmark details"].append(
        [row.get(column) for column in _BENCHMARK_HEADER]
    )


def add_trace_case(tables: Tables, artifact: Path, path: Path, model: str) -> None:
    fields = read_fields(path / "case.txt")
    batch = int(fields["Batch"])
    warmups = int(fields["Warmups"])
    steps = int(fields["Decode steps"])
    ttft: float | None = None
    itl: list[float] = []
    issue: str | None = None
    report = path / "decode_trace_report.txt"
    try:
        ttft, itl = parse_steps(report.read_text(encoding="utf-8"), steps)
    except FileNotFoundError:
        issue = "Trace report is missing"
    except ValueError as error:
        issue = str(error)
    row: dict[str, Cell] = {
        "Checkpoint": model,
        "Mode": _TRACE_MODE,
        "Batch": batch,
        "Prompt": "Fixed short prompt",
        "Trace warmups": warmups,
        "Requested ITL steps": steps,
        "Report status": "Available" if issue is None else "Incomplete",
        "TTFT (ms)": ttft,
        "ITL median (ms)": median(itl) if itl else None,
        "ITL mean (ms)": mean(itl) if itl else None,
        "ITL min (ms)": min(itl) if itl else None,
        "ITL max (ms)": max(itl) if itl else None,
        "Measured ITLs": len(itl) if itl else None,
        "Artifact case": f"{artifact.name}/{path.name}",
        "Notes": issue,
    }
    tables["Benchmark details"].append(
        [row.get(column) for column in _BENCHMARK_HEADER]
    )


def comparison_rows(detail_rows: list[Row]) -> list[Row]:
    """Put request modes side by side without joining short-prompt traces to them."""
    budgets: dict[str, set[int]] = {mode: set() for mode in MODES}
    configurations: dict[tuple[int, int, str], list[dict[str, Cell]]] = {}
    traces: list[Row] = []
    methods: set[Cell] = set()
    for detail in detail_rows:
        entry = dict(zip(_BENCHMARK_HEADER, detail, strict=True))
        model, mode, batch = entry["Checkpoint"], entry["Mode"], entry["Batch"]
        if not isinstance(model, str) or not isinstance(batch, int):
            raise ValueError("Benchmark detail is missing its checkpoint or batch")
        if mode == _TRACE_MODE:
            traces.append(
                [
                    model,
                    batch,
                    entry["Prompt"],
                    entry["Report status"],
                    entry["TTFT (ms)"],
                    entry["ITL median (ms)"],
                    entry["Measured ITLs"],
                ]
            )
            continue
        prompt, output = entry["Prompt tokens"], entry["Max new tokens"]
        if not isinstance(mode, str) or mode not in budgets:
            raise ValueError(f"Unexpected benchmark case: {mode}")
        if not isinstance(prompt, int) or not isinstance(output, int):
            raise ValueError("Request detail is missing its prompt or output budget")
        budgets[mode].add(output)
        methods.add(entry["Measurement"])
        configurations.setdefault((batch, prompt, model), []).append(entry)

    native = MEASUREMENT in methods
    if native and (len(methods) != 1 or traces):
        raise ValueError(
            "Export native benchmarks separately from suite and trace runs"
        )
    modes_and_budgets = [
        (mode, output) for mode in MODES for output in sorted(budgets[mode])
    ]
    headings = {"prefill": "Prefill", "full_model": "Generation"}
    rows: list[Row] = [
        [
            "Checkpoint",
            "Batch",
            "Prompt",
            "Report status",
            *(
                f"{headings[mode]} {output} {'token' if output == 1 else 'tokens'} (ms)"
                for mode, output in modes_and_budgets
            ),
            *(
                ["TTFT during generation (ms)"]
                if native
                else ["TTFT (ms)", "ITL median (ms)", "Measured ITLs"]
            ),
        ]
    ]
    for (batch, prompt, model), entries in sorted(configurations.items()):
        by_budget: dict[tuple[Cell, Cell], list[float]] = {}
        ttft: list[float] = []
        for entry in entries:
            timing = entry["Wall median (ms)" if native else _TIMING_HEADER[0]]
            if isinstance(timing, (int, float)):
                by_budget.setdefault(
                    (entry["Mode"], entry["Max new tokens"]), []
                ).append(timing)
            first = entry["TTFT (ms)"]
            if native and isinstance(first, (int, float)):
                ttft.append(first)
        status = (
            "Incomplete"
            if any(entry["Report status"] == "Incomplete" for entry in entries)
            else "Available"
        )
        rows.append(
            [
                model,
                batch,
                prompt,
                status,
                *(
                    median(by_budget[pair]) if pair in by_budget else None
                    for pair in modes_and_budgets
                ),
                *([median(ttft) if ttft else None] if native else [None, None, None]),
            ]
        )
    for trace in traces:
        rows.append([*trace[:4], *([None] * len(modes_and_budgets)), *trace[4:]])
    return rows


def get_run_info(repo: str, run: str) -> dict[str, object]:
    result = subprocess.run(
        [
            "gh",
            "run",
            "view",
            run,
            "--repo",
            repo,
            "--json",
            "databaseId,displayTitle,url,headSha,conclusion,status,createdAt,jobs",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    info: dict[str, object] = json.loads(result.stdout)
    if info.get("status") != "completed":
        raise ValueError(
            f"Run {run} is still {info.get('status')}; export it after completion"
        )
    return info


def build_tables(root: Path, run_info: dict[str, object]) -> Tables:
    artifacts = selected_artifacts(root)
    if not artifacts:
        raise ValueError(f"No hf-benchmarks-*-attempt-* artifacts in {root}")
    tables: Tables = {
        "Overview": [],
        "Benchmarks": [],
        "Benchmark details": [_BENCHMARK_HEADER.copy()],
        "Iterations": [
            [
                *_CONFIG_HEADER,
                "Request",
                "Wall clock (ms)",
                "Artifact case",
                "TTFT during generation (ms)",
            ]
        ],
        "Jobs": [
            [
                "Adapter / job",
                "Conclusion",
                "Runner",
                "Node",
                "Cards",
                "hf-adapters",
                "spyre-perf-suite",
                "Artifact attempt",
                "Artifact",
                "Started (UTC)",
                "Finished (UTC)",
                "Job URL",
            ]
        ],
    }
    workflow_jobs: dict[str, dict[str, str]] = {}
    jobs = run_info.get("jobs")
    if isinstance(jobs, list):
        for job in jobs:
            if isinstance(job, dict) and isinstance(job.get("name"), str):
                name: str = job["name"]
                match = re.search(r"\(([^()]+\.py)\)$", name)
                workflow_jobs[match[1] if match else name] = job

    for adapter in sorted(artifacts.keys() | workflow_jobs.keys()):
        job = workflow_jobs.get(adapter, {})
        if adapter not in artifacts:
            tables["Jobs"].append(
                [
                    adapter,
                    job.get("conclusion"),
                    *([None] * 7),
                    job.get("startedAt"),
                    job.get("completedAt"),
                    job.get("url"),
                ]
            )
            continue
        attempt, artifact = artifacts[adapter]
        environment = artifact / "environment.txt"
        fields = read_fields(environment) if environment.is_file() else {}
        tables["Jobs"].append(
            [
                adapter,
                job.get("conclusion"),
                fields.get("Runner"),
                fields.get("Node"),
                fields.get("Spyre cards"),
                fields.get("hf-adapters"),
                fields.get("spyre-perf-suite"),
                attempt,
                artifact.name,
                job.get("startedAt"),
                job.get("completedAt"),
                job.get("url"),
            ]
        )
        cases = [
            (manifest.parent, read_fields(manifest))
            for manifest in artifact.glob("*/case.txt")
        ]
        cases.sort(
            key=lambda case: (
                case[1].get("Model", ""),
                case[1].get("Mode") == "decode_trace",
                case[1].get("Mode", "") != "prefill",
                case[1].get("Config", ""),
                case[0].name,
            )
        )
        for path, fields in cases:
            mode = fields.get("Mode", "")
            if mode in MODES and fields.get("Measurement") == MEASUREMENT:
                add_native_request_case(
                    tables, artifact, path, fields["Model"], mode, fields["Config"]
                )
            elif mode in MODES:
                add_request_case(
                    tables, artifact, path, fields["Model"], mode, fields["Config"]
                )
            elif mode == "decode_trace":
                add_trace_case(tables, artifact, path, fields["Model"])

    mode_column = _BENCHMARK_HEADER.index("Mode")
    status_column = _BENCHMARK_HEADER.index("Report status")
    details = tables["Benchmark details"][1:]
    tables["Benchmarks"] = comparison_rows(details)
    native = "TTFT during generation (ms)" in tables["Benchmarks"][0]
    request_rows = [row for row in details if row[mode_column] != _TRACE_MODE]
    trace_rows = [row for row in details if row[mode_column] == _TRACE_MODE]
    tables["Overview"] = [
        ["HF adapter benchmark run", None],
        ["Run", str(run_info.get("databaseId") or "Downloaded artifacts")],
        ["Run URL", str(run_info.get("url") or "")],
        [
            "GitHub Actions conclusion",
            str(run_info.get("conclusion") or "Not available offline"),
        ],
        ["Created (UTC)", str(run_info.get("createdAt") or "")],
        ["Adapter artifacts", len(artifacts)],
        ["Request cases", len(request_rows)],
        [
            "Incomplete request reports",
            sum(row[status_column] == "Incomplete" for row in request_rows),
        ],
        ["Trace cases", len(trace_rows)],
        [
            "Incomplete trace reports",
            sum(row[status_column] == "Incomplete" for row in trace_rows),
        ],
        [
            "Request timings",
            (
                "Native comparison uses median request wall time; two warmups are excluded."
                if native
                else "Prefill and full generation use all layers. Loading and warmup are separate."
            ),
        ],
        [
            "TTFT" if native else "TTFT and ITL",
            (
                "TTFT is measured inside the same 32-token requests. One-token wall time is a separate proxy."
                if native
                else "Token trace rows use their own prompt. TTFT/ITL are outermost torch-spyre times, not client streaming latency."
            ),
        ],
        [
            "Coverage",
            "Missing values are blank. A report can be available even when its GitHub job failed.",
        ],
        [
            "Artifact attempts",
            "The latest available artifact per adapter is used; Jobs lists the run’s job conclusions separately.",
        ],
    ]
    return tables


def render(tables: Tables, output: Path, scratch: Path) -> None:
    runtime = Path(os.environ.get("HF_BENCH_NODE_RUNTIME", str(_RUNTIME))).resolve()
    bundled_node = runtime / "bin/node"
    node = str(bundled_node) if bundled_node.is_file() else shutil.which("node")
    if node is None:
        raise ValueError("Node.js is required to render the workbook")
    data = scratch / "tables.json"
    data.write_text(json.dumps(tables, allow_nan=False), encoding="utf-8")
    generated = scratch / "report.xlsx"
    subprocess.run(
        [
            node,
            str(Path(__file__).with_name("render_hf_benchmark_xlsx.mjs")),
            str(data),
            str(generated),
        ],
        check=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(generated, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run", help="GitHub Actions run ID (requires authenticated gh)"
    )
    source.add_argument(
        "--artifacts", type=Path, help="Directory of extracted adapter artifacts"
    )
    parser.add_argument("--repo", default="torch-spyre/hf-adapters")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".xlsx":
        parser.error("--output must end in .xlsx")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        with TemporaryDirectory() as directory:
            scratch = Path(directory)
            run_info: dict[str, object] = {}
            if args.run:
                run_info = get_run_info(args.repo, args.run)
                root = scratch / "artifacts"
                subprocess.run(
                    [
                        "gh",
                        "run",
                        "download",
                        args.run,
                        "--repo",
                        args.repo,
                        "--pattern",
                        "hf-benchmarks-*-attempt-*",
                        "--dir",
                        str(root),
                    ],
                    check=True,
                )
            else:
                root = args.artifacts
            tables = build_tables(root, run_info)
            render(tables, args.output.resolve(), scratch)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
