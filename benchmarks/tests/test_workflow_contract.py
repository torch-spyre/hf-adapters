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

"""bench-on-demand.yml declares every input the Jenkins orchestrator dispatches it with.

GitHub rejects a whole `workflow_dispatch` with HTTP 422 when the payload names an input the
workflow does not declare, and the orchestrator sends a fixed set -- so dropping or renaming one of
these makes the nightly and weekly bench legs fail to start, with nothing in this repository to show
why. The names below are the *declared* side (the values) of the bench cell's `config.gha.inputs`
map in spyre-frameworks `pipelines/components/hf-adapters/config.yaml`; keep them in step with it.
"""

from pathlib import Path

import regex as re
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/bench-on-demand.yml"
BENCH_MK = ROOT / "mk/bench.mk"

# Local targets that recurse into a fragment target, so they need the fragment just as much.
LOCAL_RECURSERS = {"bench-quality", "bench-perf"}

ORCHESTRATOR_INPUTS = {
    "ref",
    "repository",
    "runner_label",
    "prebaked_image",
    "run_id",
    "test_type",
    "purpose",
    "selection",
    "clickhouse_env",
    "triggering_repo",
    "triggering_sha",
    "subject_attrs",
}

# Every Selection the `selection` input is allowed to name must exist in the catalog.
SELECTIONS = {"smoke", "hf-models-nightly", "hf-models-weekly", "model-correctness"}


def workflow():
    document = yaml.safe_load(WORKFLOW.read_text())
    # `on` is the YAML 1.1 boolean true, so safe_load gives it either spelling.
    triggers = document.get("on") or document.get(True)
    return document, (triggers["workflow_dispatch"] or {}).get("inputs") or {}


def test_every_orchestrator_input_is_declared():
    _, inputs = workflow()
    missing = sorted(ORCHESTRATOR_INPUTS - set(inputs))
    assert not missing, (
        f"bench-on-demand.yml does not declare {missing}; the orchestrator's dispatch would 422 "
        "and the nightly bench leg would never start"
    )


def test_the_dispatch_inputs_stay_within_the_github_limit():
    _, inputs = workflow()
    assert (
        len(inputs) <= 25
    ), f"workflow_dispatch allows 25 inputs, this declares {len(inputs)}"


def test_the_selection_input_names_a_declared_selection():
    _, inputs = workflow()
    assert inputs["selection"]["default"] in SELECTIONS


def test_every_allowed_selection_exists_in_the_catalog():
    declared = set()
    for path in (ROOT / "benchmarks").rglob("*.yaml"):
        for doc in yaml.safe_load_all(path.read_text()):
            if isinstance(doc, dict) and doc.get("kind") == "Selection":
                declared.add(doc["metadata"]["name"])
    assert (
        SELECTIONS <= declared
    ), f"missing Selections: {sorted(SELECTIONS - declared)}"


def test_the_build_action_is_given_the_clone_directory():
    """build-hf-adapters wipes and re-clones $CLONED_HF_ADAPTERS_DIR, and the bench steps cd to it.

    No input carries it, and the runner's shell init runs those steps under `set -u`, so a workflow
    that calls the action without setting it fails on the action's first command.
    """
    document, _ = workflow()
    env = document.get("env") or {}
    assert env.get("CLONED_HF_ADAPTERS_DIR") == "${{ github.workspace }}"


def test_rows_are_routed_by_clickhouse_env_rather_than_pinned_to_dev():
    """A leg that ignores clickhouse_env files every row in dev, whatever the folder asked for."""
    text = WORKFLOW.read_text()
    assert "BENCH_CLICKHOUSE_ENV" in text
    # The schema-v2 inputs of the shared ingest action, not the retired v1 ones.
    assert "clickhouse-v2-host" in text and "clickhouse-db-v2" in text
    assert "clickhouse-pass:" not in text and "clickhouse-user:" not in text


INGEST_ACTION = "ingest-xml-to-clickhouse"


def ingest_steps():
    """Every step that hands results to the shared ClickHouse ingest action."""
    document, _ = workflow()
    steps = [
        step
        for job in document["jobs"].values()
        for step in job.get("steps") or []
        if INGEST_ACTION in (step.get("uses") or "")
    ]
    assert steps, "no step calls the shared ingest action; has the workflow moved?"
    return steps


def test_the_ingest_artifact_is_a_spec_and_only_a_fallback():
    """`artifact` takes a v2 spec, and it SHADOWS artifact-id whenever it is set.

    The shared action passes --artifact-id only while --artifact is empty, so an
    unconditional `artifact` throws away the record the identity job derived. And a bare image
    reference is no spec at all: the ingest refuses it ("spec must be id:, image:, rpm:,
    wheel:, generic:, gha: or an artifact_id"), writes no artifact_results verdict, and
    --strict then fails the step on "the artifact's verdicts were not all recorded" -- with
    every case, benchmark and kernel row already stored.
    """
    document, _ = workflow()
    perf_spec = document["jobs"]["bench"]["env"]["INGEST_ARTIFACT_SPEC"]
    for step in ingest_steps():
        inputs = step["with"]
        if step.get("id") == "ingest_quality":
            # Quality uses the identity from this case's evaluation pod.
            identity = "steps.subject.outputs.uuid"
            spec = inputs["artifact"]
        else:
            identity = "needs.artifact-identity.outputs.record"
            assert inputs["artifact"] == "${{ env.INGEST_ARTIFACT_SPEC }}"
            spec = perf_spec
        assert inputs["artifact-id"] == "${{ " + identity + " }}"
        assert f"{identity} == ''" in spec
        assert "inputs.prebaked_image != ''" in spec
        assert "format('image:{0}', inputs.prebaked_image)" in spec


def fragment_targets():
    """The targets mk/bench.mk stubs out, which is exactly the set the engine's fragment defines."""
    stub = re.search(r"^(bench-[-\w ]+):$", BENCH_MK.read_text(), re.M)
    assert stub, "mk/bench.mk no longer has the graceful-skip rule this test reads"
    return set(stub[1].split()) | LOCAL_RECURSERS


def test_every_step_that_names_the_engine_names_it_for_the_fragment_too():
    """BENCH alone is not enough: mk/bench.mk locates the engine's make fragment with BENCH_MK.

    BENCH is the engine a target calls; the fragment that *defines* bench-run and its siblings is
    found via BENCH_MK, which defaults to a bare `spyre-bench` on PATH. A step that points BENCH at
    this job's own venv while leaving that venv off PATH therefore includes no fragment at all, and
    the graceful-skip rule fails it with "bench: 'bench-run' needs spyre-bench, which is not
    installed" -- which is how the perf leg died, through `make tests` -> bench-perf -> bench-run.

    Steps are matched both ways round, because the perf step reaches bench-run through `make tests`
    and so names no bench target itself. bench-conformance.yml needs no such pairing: it puts the
    engine on PATH job-wide through GITHUB_PATH.
    """
    targets = fragment_targets()
    document, _ = workflow()
    checked = 0
    for job in document["jobs"].values():
        for step in job.get("steps") or []:
            script = step.get("run") or ""
            reaches_target = "BENCH=" in script or any(
                re.search(rf"\bmake\b.*\b{target}\b", script) for target in targets
            )
            if not reaches_target:
                continue
            checked += 1
            assert ".bench-venv/bin:${PATH}" in script or "BENCH_MK=" in script, (
                f"step {step.get('name')!r} reaches a bench target with the engine venv off PATH "
                "and no BENCH_MK, so mk/bench.mk cannot find the fragment that defines it"
            )
    assert checked, "no step reaches a bench target; has the workflow moved?"


def test_quality_launch_and_ingest_share_the_evaluator_archive():
    jobs, _ = workflow()
    quality = jobs["jobs"]["quality"]
    consumer = jobs["jobs"]["ingest-quality"]
    reusable = yaml.safe_load((ROOT / quality["uses"]).read_text())
    evaluate = reusable["jobs"]["evaluate"]
    upload = next(
        s for s in evaluate["steps"] if "upload-artifact@" in s.get("uses", "")
    )
    download = next(
        s for s in consumer["steps"] if "download-artifact@" in s.get("uses", "")
    )
    ingest = next(s for s in consumer["steps"] if s.get("id") == "ingest_quality")
    assert consumer["needs"] == "quality"
    assert quality["with"]["bench_engine_ref"]
    assert upload["with"]["name"] == download["with"]["name"]
    assert ingest["with"]["benchmarks-dir"].endswith("/" + download["with"]["path"])
    assert "bench-dir" not in ingest["with"] and "purpose" not in ingest["with"]
