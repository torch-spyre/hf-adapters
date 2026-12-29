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

"""CPU-only tests for the JUnit tier tags (no hardware, no models needed).

Two invariants matter here:

1. `SUITE_TIERS` matches the workflow's `if:` gates, which are what actually decide
   whether a suite runs. A drifted table silently mis-reports coverage.
2. Membership is never expanded up a tier ladder. Many gated suites are
   `[regression, trunk, unit]` with NO `integration`, so closing the ladder would claim
   integration coverage for suites that never ran under it and skip real tests.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

import tests._tier_tags as tier_tags_module
from tests._tier_tags import (
    SUITE_TIERS,
    model_tag,
    platform_tag,
    result_tags,
    tier_tags,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "_test_matrix.yaml"
_MAKEFILE = _REPO_ROOT / "Makefile"
_MODULE_CONFIGS = _REPO_ROOT / "tests" / "configs" / "module_tests"
_MODULE_CONFIG_GENERATOR = (
    _REPO_ROOT / "utils" / "module_discovery" / "auto_generate_module_config.py"
)

_TIERS = ("smoke", "unit", "integration", "regression", "trunk")

# Suites that intentionally carry no tier; see the module docstring in _tier_tags.py for
# why each one is out.
_UNTIERED = {
    "perf",
    "quality",  # Benchmark JSON; no pytest JUnit tier tags.
    "edge_cases",
    "multibatch",
    "multicard_smoke",
    "adapter_coverage",
    "model_module",
    "model_support",
}


def _workflow_gates() -> dict[str, set[str]]:
    """suite key -> tiers, parsed from each suite job's `if:` gate."""
    doc = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    gates: dict[str, set[str]] = {}
    for spec in doc["jobs"].values():
        cond = spec.get("if") or ""
        if "resolve-test-type" not in cond:
            continue
        suite = re.search(r"contains\(format\(' \{0\} ',[^)]*\), ' ([a-z_]+) '\)", cond)
        if not suite:
            continue
        gates[suite.group(1)] = {
            t for t in _TIERS if re.search(rf"outputs\.test_type == '{t}'", cond)
        }
    return gates


# ── the table tracks the workflow ───────────────────────────────────────────────


def test_workflow_gates_are_parseable() -> None:
    """Guards the parser itself: if the `if:` shape changes, the drift test below would
    silently compare against an empty dict and pass."""
    gates = _workflow_gates()
    assert len(gates) >= 12, f"only parsed {len(gates)} suite gates"
    assert all(
        tiers for suite, tiers in gates.items() if suite not in _UNTIERED
    ), "a tiered gate parsed with no tiers"


def test_table_matches_the_workflow_gates():
    """The workflow is the source of truth -- it is what decides whether a suite runs."""
    gates = _workflow_gates()
    mismatches = {
        suite: (sorted(tiers), sorted(SUITE_TIERS.get(suite, ())))
        for suite, tiers in gates.items()
        if suite not in _UNTIERED and tiers != set(SUITE_TIERS.get(suite, ()))
    }
    assert not mismatches, f"SUITE_TIERS drifted from the workflow: {mismatches}"


def test_every_tiered_table_entry_is_a_real_workflow_suite():
    """The other direction: no invented suite keys."""
    gates = _workflow_gates()
    unknown = sorted(set(SUITE_TIERS) - set(gates))
    msg = f"SUITE_TIERS names suites the workflow does not gate: {unknown}"
    assert not unknown, msg


def test_untiered_suites_are_absent_from_the_table():
    assert not (_UNTIERED & set(SUITE_TIERS))


# ── model_module is tagged by the oot_framework, from each config's labels ─────


def test_module_configs_declare_the_workflow_tiers():
    """Unlabelled configs emit no testtype__ tag, so their cases drop out of every tier."""
    want = sorted(_workflow_gates()["model_module"])
    configs = sorted(_MODULE_CONFIGS.glob("*.yaml"))
    assert configs, f"no module configs under {_MODULE_CONFIGS}"
    labels = {
        p.name: sorted(
            yaml.safe_load(p.read_text())["test_suite_config"].get("labels") or []
        )
        for p in configs
    }
    wrong = {name: got for name, got in labels.items() if got != want}
    assert not wrong, f"module configs whose labels differ from {want}: {wrong}"


def test_module_config_generator_emits_the_workflow_tiers():
    """Regenerating a config must not drop the labels the checked-in ones carry."""
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location(
        "auto_generate_module_config", _MODULE_CONFIG_GENERATOR
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    doc = yaml.safe_load(gen.generate_unified_yaml_config([], "some-model"))
    assert sorted(doc["test_suite_config"]["labels"]) == sorted(
        _workflow_gates()["model_module"]
    )


# ── the Makefile carries a SECOND, already-drifted copy ─────────────────────────


def _makefile_suites_by_tier() -> dict[str, set[str]]:
    """suite key -> tiers, from the integration recipe and the other tiers' case block."""
    mk = _MAKEFILE.read_text(encoding="utf-8")
    patterns = {
        (
            "regression",
            "trunk",
        ): r'\*" regression "\*\|\*" trunk "\*\) suites="([^"]+)"',
        ("unit",): r'\*" unit "\*\) suites="([^"]+)"',
    }
    out = {
        suite: {"integration"}
        for suite in re.findall(r"^\s+run_integration_suite (\w+) ", mk, re.MULTILINE)
    }
    for tiers, pat in patterns.items():
        m = re.search(pat, mk)
        assert m, f"could not find the {tiers} branch of the Makefile case block"
        for suite in m.group(1).split():
            out.setdefault(suite, set()).update(tiers)
    return out


def test_the_makefile_copy_is_known_to_disagree_with_the_workflow() -> None:
    """Documents known divergences rather than asserting the two agree.

    `make tests` and CI maintain the tier->suite mapping separately, and they have
    already drifted. This test pins the known set so a NEW divergence shows up as a
    failure, and so nobody "fixes" _tier_tags.py against the wrong copy. Reconciling
    them is a separate change with real behaviour impact -- it would alter which suites
    `make tests` runs.
    """
    workflow = _workflow_gates()
    makefile = _makefile_suites_by_tier()
    diffs = {
        suite: (
            sorted(workflow.get(suite, set())) or None,
            sorted(makefile.get(suite, set())) or None,
        )
        for suite in set(workflow) | set(makefile)
        if workflow.get(suite, set()) != makefile.get(suite, set())
    }
    assert diffs == {
        # CI has no tier gate for it (runs unconditionally); the Makefile tiers it.
        "adapter_coverage": (None, ["regression", "trunk", "unit"]),
        # CI-only: no Makefile target at all (CI drives torchrun directly).
        "multicard_smoke": (["regression", "trunk", "unit"], None),
        # Makefile:8 documents this as an integration suite and CI agrees; the
        # Makefile's own case block omits it from unit AND integration.
        "model_components": (
            ["integration", "regression", "trunk", "unit"],
            ["regression", "trunk"],
        ),
    }, f"the workflow/Makefile divergence changed: {diffs}"


# ── no ladder inference ────────────────────────────────────────────────────────


def test_a_ladder_would_over_claim_this_repos_suites():
    """The reason membership is declared and not inferred, re-derived from the table.

    If this ever finds zero over-claims, the ladder has become safe FOR THESE SUITES --
    a property of the current gates, not a licence to start inferring it.
    """
    ladder = ("unit", "integration", "regression", "trunk")
    over = []
    for suite, declared in SUITE_TIERS.items():
        idx = [ladder.index(t) for t in declared if t in ladder]
        if not idx:
            continue
        missing = set(ladder[min(idx) :]) - set(declared)
        if missing:
            over.append((suite, sorted(missing)))
    assert over, "a ladder no longer over-claims; do not start inferring it"


def test_tags_are_the_declared_set_not_the_ladder_closure():
    """A `[regression, trunk, unit]` suite must NOT be tagged integration, even though
    integration sits between unit and regression in the ladder."""
    tags = tier_tags("load")
    assert "testtype__integration" not in tags
    assert sorted(tags) == [
        "testtype__regression",
        "testtype__trunk",
        "testtype__unit",
    ]


def test_an_integration_suite_is_tagged_integration():
    granite = {"model_path": "ibm-granite/granite-vision-4.1-4b"}
    tag = ("tag", "testtype__integration")
    assert tag in result_tags("vlm", granite)
    assert tag not in result_tags("token_compare", granite)


def test_unregistered_model_has_no_integration_tag():
    for suite in ("token_compare", "vlm"):
        assert "testtype__integration" not in tier_tags(suite, "unregistered/model")


# ── behaviour at the edges ─────────────────────────────────────────────────────


def test_unknown_suite_tags_nothing():
    """Empty, not an exception: a reporting gap must not fail a test run."""
    assert tier_tags("no_such_suite") == []
    assert tier_tags("") == []


def test_untiered_suite_tags_no_tier():
    assert tier_tags("perf") == []
    assert tier_tags("multicard_smoke") == []


# ── the model tag ─────────────────────────────────────────────────────────────


def test_model_tag_from_model_path():
    assert model_tag({"model_path": "ibm-granite/granite-3.3-8b"}) == (
        "model__ibm-granite/granite-3.3-8b"
    )


def test_model_tag_takes_the_first_element_of_a_tuple():
    assert model_tag({"model_path": ("ibm/granite", "extra")}) == "model__ibm/granite"


def test_model_tag_prefers_a_name_attribute():
    class Info:
        name = "ibm/granite"

    assert model_tag({"model_info": Info()}) == "model__ibm/granite"


def test_model_tag_absent_when_no_model_param():
    assert model_tag({}) is None
    assert model_tag({"dtype": "float16"}) is None


def test_model_tag_absent_for_none_or_blank():
    assert model_tag({"model_path": None}) is None
    assert model_tag({"model_path": "  "}) is None


# ── the emitted pairs ─────────────────────────────────────────────────────────


def test_result_tags_emits_model_then_tiers():
    pairs = result_tags("token_compare", {"model_path": "gpt2"})
    assert [n for n, _ in pairs] == ["tag"] * len(pairs)
    assert [v for _, v in pairs] == [
        platform_tag(),
        "model__gpt2",
        "testtype__integration",
        "testtype__regression",
        "testtype__trunk",
        "testtype__unit",
    ]


def test_result_tags_carries_only_the_platform_when_there_is_nothing_else():
    assert result_tags("", {}) == [("tag", platform_tag())]


@pytest.mark.parametrize(
    "machine, expected",
    [
        ("x86_64", "platform__x86_64"),
        ("ppc64le", "platform__ppc64le"),
        ("", "platform__unknown"),
    ],
)
def test_platform_tag_matches_torch_spyre_normalization(monkeypatch, machine, expected):
    monkeypatch.setattr(tier_tags_module.platform, "machine", lambda: machine)
    assert platform_tag() == expected


def test_tag_values_match_the_ingest_namespace_form():
    """`namespace__value`, the shape the ClickHouse ingest reads off
    `<property name="tag" value="..."/>`."""
    for name, value in result_tags("smoke", {"model_path": "ibm/granite"}):
        assert name == "tag"
        assert re.fullmatch(r"[a-z_]+__\S+", value), value
