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

"""Identity conformance: definitions derive the ids the ingest writes, and a drift is caught."""

import shutil
import subprocess
import sys
from pathlib import Path

import check_identity_ids as chk
import pytest
import yaml

pytest.importorskip("spyre_bench")
pytest.importorskip("spyre_clickhouse_ingest")
pytest.importorskip("lxml")


def test_the_catalog_matches_the_golden_table() -> None:
    code, msgs = chk.check()
    assert code == 0, msgs
    assert "174 cases" in msgs[0]


def test_every_model_case_derives_the_id_of_the_ingest_report_row() -> None:
    results, BenchmarkId = chk.load_ingest()
    cases = chk.declared()
    rows, bad = chk.table(results, BenchmarkId, cases, chk.bare_models())
    assert not bad
    assert sum(r[2] == "report" for r in rows) == 174


def edited_copy(tmp_path, old, new):
    """A catalog copy with one substitution in project.yaml, where the model rows now live.

    It asserts the substitution happened: a helper that silently edits nothing would make every
    test below pass for the wrong reason.
    """
    cat = tmp_path / "benchmarks"
    shutil.copytree(
        chk.CATALOG, cat, ignore=shutil.ignore_patterns("tests", "tools", "__pycache__")
    )
    path = cat / "project.yaml"
    text = path.read_text()
    assert old in text, f"{old!r} is not in project.yaml"
    path.write_text(text.replace(old, new))
    return cat


def test_a_changed_discriminator_fails_the_check(tmp_path):
    cat = edited_copy(tmp_path, "value: model}", "value: op}")
    code, msgs = chk.check(catalog=cat)
    assert code == 1 and any("gpt2" in m for m in msgs)


def test_a_changed_name_fails_the_check(tmp_path):
    cat = edited_copy(tmp_path, "{name: gpt2, model:", "{name: gpt-two, model:")
    code, msgs = chk.check(catalog=cat)
    assert code == 1


def test_a_schedule_annotation_is_a_lint_error(tmp_path):
    cat = edited_copy(
        tmp_path,
        "metadata: {name: hf-adapters, owner: hf-adapters}",
        "metadata: {name: hf-adapters, annotations: {schedule.preferred: nightly}}",
    )
    assert any("cadence" in p for p in chk.lint(cat))


def test_the_check_runs_as_a_script():
    out = subprocess.run(
        [sys.executable, str(chk.ROOT / "benchmarks/tools/check_identity_ids.py")],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr


def test_quality_selection_matches_the_workflow_matrix(tmp_path):
    import json

    workflow = subprocess.check_output(
        [sys.executable, "benchmarks/tools/quality_cases.py", "--matrix"],
        cwd=chk.ROOT,
        text=True,
    )
    expected = {
        r["case"]: (r["model"], r["benchmark"]) for r in json.loads(workflow)["include"]
    }
    central = chk.shared_catalog()
    plan = tmp_path / "plan.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "spyre_bench",
            "plan",
            "--catalog",
            str(chk.CATALOG),
            "--central",
            central,
            "--purpose",
            "on-demand",
            "--environment",
            "spyre-1card",
            "--selection",
            "model-correctness",
            "--arch",
            "x86_64",
            "--out",
            str(plan),
        ],
        check=True,
        cwd=chk.ROOT,
    )
    # The engine hashes the catalog weights, but the evaluator loads the
    # repository and revision from the command. They must identify the same pin.
    shared = {
        (doc["kind"], doc["metadata"]["name"]): doc["spec"]
        for path in Path(central).glob("*.yaml")
        for doc in yaml.safe_load_all(path.read_text())
        if doc and doc["kind"] in ("Asset", "Model")
    }
    actual = {}
    for case in json.loads(plan.read_text())["cases"]:
        target, command, *flags = case["command"]
        assert (target, command, case["action"], case["repeats"]) == (
            "make",
            "bench-eval-case",
            "run",
            1,
        )
        args = dict(arg.split("=", 1) for arg in flags)
        model = shared["Model", case["case_props"]["system.model"]]
        (weights,) = (a["asset"] for a in model["assets"] if a["role"] == "weights")
        source = shared["Asset", weights]["source"]
        assert source["uri"] == "hf://models/" + args["BENCH_EVAL_MODEL"]
        assert source["revision"] == args["BENCH_EVAL_REVISION"]
        actual[case["name"]] = (args["BENCH_EVAL_MODEL"], args["BENCH_EVAL_TASK"])
    assert actual == expected
