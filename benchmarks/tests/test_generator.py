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

"""The generated model definitions follow perf.yaml and declare the ingest's identity, run command and cost."""

import generate_bench_definitions as gen
import yaml
from bench_model_cases import cases_for


def adopted(suite="models"):
    """(defaults, slot rows) of the model-layer bundle this catalog adopts."""
    project = yaml.safe_load_all((gen.OUT_DIR / "project.yaml").read_text())
    spec = next(d for d in project if d["kind"] == "Project")["spec"]
    adopt = next(a for a in spec["adopts"] if a["bundle"] == "model-layer")
    return adopt["defaults"][suite], adopt["slots"]["models"]


def test_generated_files_are_current():
    stale = sorted(p.name for p, text in gen.build().items() if p.read_text() != text)
    assert stale == []


def test_every_perf_model_has_a_benchmark_with_six_cases():
    perf = yaml.safe_load(gen.PERF_YAML.read_text())
    models = gen._models(perf, "nightly") + gen._models(perf, "weekly")
    cases, missing = cases_for(models)
    assert not missing
    assert len(cases) == 6 * len(set(models))
    assert len(set(cases)) == len(cases)


def test_a_model_without_a_definition_is_reported_not_guessed():
    cases, missing = cases_for(["org/not-in-perf-yaml"])
    assert cases == [] and missing == ["org/not-in-perf-yaml"]


def test_the_adopted_suite_declares_identity_and_command_but_no_cadence():
    defaults, _ = adopted()
    identity = defaults["identity"]
    assert identity["mode"] == "ingest" and identity["profile"] == "kernel"
    assert [d["key"] for d in identity["discriminators"]] == [
        "record_type", "config_name", "input_shapes", "run_mode", "kernel_name", "is_total",
    ]  # fmt: skip
    # The command names a make target, never a script path: mk/bench.mk is the one place the runner
    # lives, so moving it is a one-line change instead of a regenerate.
    command = defaults["run"]["command"]
    assert command[:2] == ["make", "bench-model-case"]
    # The series name is the slot's, not the Benchmark's: one bundle Benchmark serves every model.
    assert "BENCH_CASE_NAME={case.flags.bench_name}" in command
    assert not [a for a in command if a.endswith(".py")]
    assert "schedule" not in defaults


def test_every_model_row_declares_a_name_a_path_a_tier_and_a_cost():
    _, rows = adopted()
    assert rows
    for row in rows:
        assert set(row) == {"name", "model", "tier", "est_hours"}, row
        assert row["tier"] in ("sanity", "core", "extended")
        assert row["est_hours"] > 0
    assert len({r["name"] for r in rows}) == len(rows)


def test_the_smoke_selection_names_a_declared_case():
    smoke = yaml.safe_load_all((gen.OUT_DIR / "selections.yaml").read_text())
    smoke = next(d for d in smoke if d["metadata"]["name"] == "smoke")
    assert smoke["spec"]["cases"][0].startswith("gpt2/")
