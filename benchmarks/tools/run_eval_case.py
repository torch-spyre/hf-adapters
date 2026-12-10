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

"""Launch the same model/benchmark pair as the LM evaluation workflow.

The engine case identifies an execution. Its raw ingest input is the evaluator's
own benchmarks.json: each leaf/filter/unit retains its protocol and denominator.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evals.lm_eval.run_benchmarks import digest, load_suite  # noqa: E402


def record(output, model, spec, revision, repeat_dir, raw_dir):
    benchmark = spec["id"]
    payload = output / "benchmarks.json"
    rows = json.loads(payload.read_text())["benchmarks"]
    if not rows or any(
        row["name"] != benchmark
        or row["backend"] != "spyre"
        or row["props"]["model"] != model
        or not row["measurements"]
        or row["iterations"] <= 0
        for row in rows
    ):
        raise ValueError(
            f"{payload}: expected Spyre measurements for {model}/{benchmark}"
        )
    report = json.loads((output / "attachments/report.json").read_text())
    if report["backend"] != "spyre" or report["suite"]["benchmarks"] != [spec]:
        raise ValueError(
            f"{output}: archive does not match the configured Spyre benchmark"
        )
    result = report["models"][model][benchmark]
    if result["status"] != "completed":
        raise ValueError(f"{model}/{benchmark}: {result['status']}")
    protocol = result["protocol"]
    if protocol["model_sha"] != revision:
        raise ValueError(
            f"{model}: evaluation used a different checkpoint than the catalog"
        )
    # Count actual documents once per leaf, even when filters or instruction
    # metrics score the same prompts several times. Scores remain in the payload.
    count = sum(task["count"] for task in protocol["samples"].values())
    if not count:
        raise ValueError(f"{model}/{benchmark}: no samples")
    samples = {"llm.eval.n_samples": [count]}
    for row in rows:
        props = row["props"]
        for metric, value in row["measurements"].items():
            key = f"lm_eval.{props['task']}.{props['filter']}.{metric}"
            if key in samples:
                raise ValueError(f"{payload}: duplicate score {key}")
            samples[key] = [value]
    metrics = {
        "samples": samples,
        "props": {
            "run.quality.harness": "lm_eval",
            "run.quality.harness_version": protocol["packages"]["lm_eval"],
            "run.quality.model_revision": protocol["model_sha"],
        },
    }
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(payload, raw_dir / "benchmarks.json")
    (repeat_dir / "metrics.json").write_text(json.dumps(metrics))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument(
        "--from-run", type=Path, help="read an existing single-case workflow archive"
    )
    ap.add_argument("--repeat-dir", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    # Single-case CI writes directly to the workflow archive (including on failure).
    # Local selections give every case and repeat its own fresh output directory.
    output = Path(
        os.environ.get("LM_EVAL_OUTPUT_DIR") or args.repeat_dir / "lm-eval"
    ).resolve()
    try:
        specs = {s["id"]: s for s in load_suite(args.config)["benchmarks"]}
        spec = specs[args.benchmark]
        if args.settings != digest(spec):
            raise ValueError(
                "suite settings differ from the catalog; run make bench-generate"
            )
        if args.from_run:
            output = args.from_run
        else:
            command = [
                sys.executable, "-u", "-m", "evals.lm_eval.run_benchmarks",
                "--backend", "spyre", "--config", args.config, "--model", args.model,
                "--benchmark", args.benchmark, "--model-revision", args.revision,
                "--output-dir", str(output),
            ]  # fmt: skip
            rc = subprocess.run(command, cwd=ROOT).returncode
            if rc:
                return rc
        record(output, args.model, spec, args.revision, args.repeat_dir, args.raw_dir)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"{args.benchmark}: cannot record LM evaluation: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
