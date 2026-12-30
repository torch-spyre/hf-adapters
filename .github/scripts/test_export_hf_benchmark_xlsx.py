"""Exercise the workbook inputs without GitHub, Spyre, or a Node runtime."""

import json
from pathlib import Path

from export_hf_benchmark_xlsx import BENCHMARK_METRICS, Cell, build_tables
from native_benchmark import benchmark_cases


def write_case(artifact: Path, name: str, manifest: str) -> Path:
    path = artifact / name
    path.mkdir(parents=True)
    (path / "case.txt").write_text(manifest, encoding="utf-8")
    return path


def records(rows: list[list[Cell]]) -> list[dict[Cell, Cell]]:
    return [dict(zip(rows[0], row, strict=True)) for row in rows[1:]]


def test_request_and_trace_are_separate_and_exclude_unrequested_metrics(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "hf-benchmarks-hf_granite.py-attempt-1"
    request = write_case(
        artifact, "full.01", "Model: org/alpha\nMode: full_model\nConfig: 4 512 32\n"
    )
    requests = "\n".join(f"{key} 100" for key, _ in BENCHMARK_METRICS)
    (request / "report_hf.txt").write_text(
        f"Granite Config: alpha_full_model\n{requests}\npt_util% 999\n"
        "Granite Config: alpha_one_block\nwall_clock_ms.mean_ms 888\n",
        encoding="utf-8",
    )
    (request / "benchmark.log").write_text(
        "Block: full_blocks\nBatch size: 4\nGenerate budget: 32\n"
        "Sampling: greedy, min_new_tokens=max_new_tokens\n"
        "Running 2 benchmark iterations...\nIteration 1/2: 90ms\nIteration 2/2: 110ms\n"
        "Block: one_block\nRunning 1 benchmark iterations...\nIteration 1/1: 888ms\n",
        encoding="utf-8",
    )
    write_case(
        artifact, "decode.01", "Model: org/alpha\nMode: decode\nConfig: 4 512 32\n"
    )
    trace = write_case(
        artifact,
        "trace.01",
        "Model: org/alpha\nMode: decode_trace\nBatch: 1\nDecode steps: 2\nWarmups: 2\n",
    )
    (trace / "decode_trace_report.txt").write_text(
        "per-step breakdown (time in msec)\nstep torch-spyre\nttft 17.361\nitl_0001 3\nitl_0002 7\n",
        encoding="utf-8",
    )
    tables = build_tables(
        tmp_path,
        {
            "conclusion": "failure",
            "jobs": [{"name": "weekly (hf_granite.py)", "conclusion": "failure"}],
        },
    )
    [benchmark, latency] = records(tables["Benchmark details"])
    assert benchmark["Mode"] == "full_model"
    assert benchmark["End-to-end wall clock (ms)"] == 100
    assert benchmark["Wall median (ms)"] == 100
    assert benchmark["Output tokens/s"] == 1280
    assert benchmark["ITL median (ms)"] is None
    assert [row["Wall clock (ms)"] for row in records(tables["Iterations"])] == [
        90,
        110,
    ]
    assert latency["Mode"] == "Token trace"
    assert latency["Prompt"] == "Fixed short prompt"
    assert latency["Prompt tokens"] is None
    assert latency["End-to-end wall clock (ms)"] is None
    assert latency["ITL median (ms)"] == 5
    assert latency["Report status"] == "Available"
    [comparison, trace_comparison] = records(tables["Benchmarks"])
    assert comparison["Generation 32 tokens (ms)"] == 100
    assert comparison["ITL median (ms)"] is None
    assert trace_comparison["Generation 32 tokens (ms)"] is None
    assert trace_comparison["ITL median (ms)"] == 5
    assert trace_comparison["Prompt"] == "Fixed short prompt"
    overview = dict(tables["Overview"])
    assert overview["Request cases"] == 1 and overview["Trace cases"] == 1
    assert overview["GitHub Actions conclusion"] == "failure"
    assert "999" not in str(tables) and "888" not in str(tables)
    assert "17.361" not in str(tables)
    assert all("ttft" not in str(rows[0]).lower() for rows in tables.values())
    assert records(tables["Jobs"])[0]["Conclusion"] == "failure"


def test_latest_whole_artifact_wins_and_missing_reports_stay_blank(
    tmp_path: Path,
) -> None:
    manifest = "Model: org/alpha\nMode: prefill\nConfig: 1 512 1\n"
    write_case(
        tmp_path / "hf-benchmarks-hf_granite.py-attempt-1", "discarded", manifest
    )
    write_case(tmp_path / "hf-benchmarks-hf_granite.py-attempt-2", "picked", manifest)
    tables = build_tables(tmp_path, {})
    [row] = records(tables["Benchmark details"])
    assert row["Report status"] == "Incomplete"
    assert row["End-to-end wall clock (ms)"] is None
    assert row["Artifact case"] == "hf-benchmarks-hf_granite.py-attempt-2/picked"
    assert dict(tables["Overview"])["Trace cases"] == 0


def test_comparison_pivots_output_budgets_without_crossing_shapes(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "hf-benchmarks-hf_granite.py-attempt-1"
    cases = (
        ("prefill", "1 512 1", 10),
        ("full_model", "1 512 5", 40),
        ("full_model", "1 512 5", 50),
        ("full_model", "1 512 32", 100),
        ("full_model", "1 1024 32", 150),
    )
    for index, (mode, config, duration) in enumerate(cases):
        case = write_case(
            artifact, str(index), f"Model: org/alpha\nMode: {mode}\nConfig: {config}\n"
        )
        report = "\n".join(f"{key} {duration}" for key, _ in BENCHMARK_METRICS)
        (case / "report_hf.txt").write_text(
            f"Granite Config: alpha_full_model\n{report}\n", encoding="utf-8"
        )
    tables = build_tables(tmp_path, {})
    [short, long] = records(tables["Benchmarks"])
    assert short["Prompt"] == 512 and long["Prompt"] == 1024
    assert short["Prefill 1 token (ms)"] == 10 and long["Prefill 1 token (ms)"] is None
    assert (
        short["Generation 5 tokens (ms)"] == 45
        and long["Generation 5 tokens (ms)"] is None
    )
    assert (
        short["Generation 32 tokens (ms)"] == 100
        and long["Generation 32 tokens (ms)"] == 150
    )
    assert len(records(tables["Benchmark details"])) == len(cases)


def write_native_case(
    artifact: Path,
    mode: str,
    budget: int,
    wall: list[float],
    ttft: list[float],
    *,
    batch: int = 1,
    prompt: int = 512,
) -> None:
    case = write_case(
        artifact,
        f"{mode}-{batch}-{prompt}",
        f"Model: org/alpha\nMode: {mode}\nConfig: {batch} {prompt} {budget}\nMeasurement: bench_spec\n",
    )
    (case / "result.json").write_text(
        json.dumps(
            {
                "phase": "full_model",
                "warmup": 2,
                "iters": 20,
                "tokens_per_call": budget,
                "eos_disabled": True,
                "samples_ms": wall,
                "ttft": {"samples_ms": ttft},
            }
        ),
        encoding="utf-8",
    )


def test_native_comparison_reports_wall_medians_without_ttft(tmp_path: Path) -> None:
    artifact = tmp_path / "hf-benchmarks-hf_granite.py-attempt-1"
    write_native_case(artifact, "prefill", 1, [10.0] * 19 + [100.0], [9.0] * 20)
    write_native_case(artifact, "full_model", 32, [100.0] * 19 + [1000.0], [15.0] * 20)
    tables = build_tables(tmp_path, {})
    [row] = records(tables["Benchmarks"])
    assert row["Prefill 1 token (ms)"] == 10
    assert row["Generation 32 tokens (ms)"] == 100
    assert "ITL median (ms)" not in row
    assert all("ttft" not in str(rows[0]).lower() for rows in tables.values())
    iterations = records(tables["Iterations"])
    assert [row["Wall clock (ms)"] for row in iterations] == (
        [10] * 19 + [100] + [100] * 19 + [1000]
    )


def test_invalid_native_pair_is_not_reported_as_success(tmp_path: Path) -> None:
    artifact = tmp_path / "hf-benchmarks-hf_granite.py-attempt-1"
    write_native_case(artifact, "full_model", 32, [100.0] * 20, [101.0] * 20)
    tables = build_tables(tmp_path, {})
    [row] = records(tables["Benchmarks"])
    assert row["Report status"] == "Incomplete"
    assert row["Generation 32 tokens (ms)"] is None
    assert not records(tables["Iterations"])


def test_native_matrix_keeps_shapes_and_batch_throughput_separate(
    tmp_path: Path,
) -> None:
    assert benchmark_cases() == [
        "prefill 1 128 1",
        "full_model 1 128 32",
        "prefill 1 512 1",
        "full_model 1 512 32",
        "prefill 1 1024 1",
        "full_model 1 1024 32",
        "prefill 4 512 1",
        "full_model 4 512 32",
    ]
    artifact = tmp_path / "hf-benchmarks-hf_granite.py-attempt-1"
    for case in benchmark_cases():
        mode, batch_text, prompt_text, budget_text = case.split()
        batch, prompt, budget = map(int, (batch_text, prompt_text, budget_text))
        duration = float(batch * prompt + budget)
        write_native_case(
            artifact,
            mode,
            budget,
            [duration] * 20,
            [1.0] * 20,
            batch=batch,
            prompt=prompt,
        )
    tables = build_tables(tmp_path, {})
    comparison = records(tables["Benchmarks"])
    assert [(row["Batch"], row["Prompt"]) for row in comparison] == [
        (1, 128),
        (1, 512),
        (1, 1024),
        (4, 512),
    ]
    assert comparison[-1]["Prefill 1 token (ms)"] == 2049
    assert comparison[-1]["Generation 32 tokens (ms)"] == 2080
    details = records(tables["Benchmark details"])
    [batched] = [
        row for row in details if row["Batch"] == 4 and row["Mode"] == "full_model"
    ]
    assert batched["Output tokens/s"] == 1000 * 4 * 32 / 2080
    assert len(records(tables["Iterations"])) == 160
