# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the handoff from the LM workflow archive to a real spyre-bench case."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import run_eval_case as rec

from evals.lm_eval.dashboard import dashboard_results
from evals.lm_eval.run_benchmarks import digest, load_suite, model_key

MODEL = "Qwen/Qwen3-8B"
CONFIG = rec.ROOT / "evals/lm_eval/benchmarks.yaml"


@pytest.fixture
def archive(tmp_path):
    # Use a real multi-denominator report shape, with offline fixture values.
    benchmark = "ifeval"
    reference = CONFIG.parent / "references" / f"{model_key(MODEL)}.json"
    result = json.loads(reference.read_text())["models"][MODEL][benchmark]
    specs = [s for s in load_suite(CONFIG)["benchmarks"] if s["id"] == benchmark]
    report = {
        "backend": "spyre",
        "models": {MODEL: {benchmark: result}},
        "suite": {"benchmarks": specs},
    }
    run = tmp_path / "archive"
    (run / "attachments").mkdir(parents=True)
    (run / "attachments/report.json").write_text(json.dumps(report))
    (run / "benchmarks.json").write_text(json.dumps(dashboard_results(report)))
    return run, result["protocol"]["model_sha"]


def test_engine_reads_the_workflow_archive_without_rescoring(tmp_path, archive):
    pytest.importorskip("spyre_bench")
    pytest.importorskip("spyre_clickhouse_ingest")
    run, _ = archive
    out = tmp_path / "bench"
    subprocess.run(
        [
            "make",
            "bench-run",
            "BENCH_TYPE=quality",
            "BENCH_SUBJECT_ID=aa55aa55-aa55-4a55-8a55-aa55aa55aa55",
            f"BENCH_CASES=lm-eval-{model_key(MODEL).lower()}-ifeval",
            "BENCH_ARCH=x86_64",
            f"BENCH_RESULTS_DIR={out}",
            f"BENCH_EVAL_FROM_RUN={run}",
        ],
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        },
        cwd=rec.ROOT,
        check=True,
    )
    (case,) = json.loads((out / "run.json").read_text())["cases"]
    case_dir = out / case["dir"]
    assert case["status"] == "ok"
    assert (case_dir / "raw/benchmarks.json").read_bytes() == (
        run / "benchmarks.json"
    ).read_bytes()
    rows = json.loads((run / "benchmarks.json").read_text())["benchmarks"]
    assert {r["props"]["sample_unit"] for r in rows} == {"prompt", "instruction"}
    assert len({r["iterations"] for r in rows}) == 2
    (sidecar,) = case_dir.glob("repeat-*/metrics.json")
    samples = json.loads(sidecar.read_text())["samples"]
    for row in rows:
        for metric, score in row["measurements"].items():
            assert samples[f"lm_eval.ifeval.{row['props']['filter']}.{metric}"] == [
                score
            ]
    (prompt_count,) = {
        row["iterations"] for row in rows if row["props"]["sample_unit"] == "prompt"
    }
    assert samples["llm.eval.n_samples"] == [prompt_count]
    result = json.loads((out / case["result"]).read_text())
    metrics = result["status"]["aggregate"]["metrics"]
    assert metrics["llm.eval.n_samples"]["value"] == prompt_count


def test_rejects_an_archive_for_another_protocol(tmp_path, archive):
    run, sha = archive
    changed = tmp_path / "config.yaml"
    changed.write_text(CONFIG.read_text().replace("seed: 1234", "seed: 1235"))
    with pytest.raises(ValueError, match="configured Spyre benchmark"):
        spec = next(s for s in load_suite(changed)["benchmarks"] if s["id"] == "ifeval")
        rec.record(run, MODEL, spec, sha, tmp_path, tmp_path / "raw")
    assert not (tmp_path / "raw/benchmarks.json").exists()


def test_nonzero_evaluator_exit_is_propagated_without_publishing(tmp_path, monkeypatch):
    def fail(argv, cwd):
        assert argv[1:4] == ["-u", "-m", "evals.lm_eval.run_benchmarks"]
        assert argv[argv.index("--model") + 1] == MODEL
        assert argv[argv.index("--benchmark") + 1] == "gpqa_diamond"
        assert argv[argv.index("--config") + 1] == str(CONFIG)
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(subprocess, "run", fail)
    assert (
        rec.main(
            [
                "--model",
                MODEL,
                "--benchmark",
                "gpqa_diamond",
                "--config",
                str(CONFIG),
                "--settings",
                digest(
                    next(
                        s
                        for s in load_suite(CONFIG)["benchmarks"]
                        if s["id"] == "gpqa_diamond"
                    )
                ),
                "--revision",
                "a" * 40,
                "--repeat-dir",
                str(tmp_path),
                "--raw-dir",
                str(tmp_path / "raw"),
            ]
        )
        == 7
    )
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "raw").exists()
