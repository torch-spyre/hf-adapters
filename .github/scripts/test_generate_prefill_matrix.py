"""Validate the perf.yaml model selection without importing the Spyre runtime."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from generate_prefill_matrix import group_models_by_adapter, read_models

_SCRIPT = Path(__file__).with_name("generate_prefill_matrix.py")


def test_groups_all_checkpoints_for_an_adapter_in_list_order() -> None:
    assert group_models_by_adapter(
        ["org/first", "org/other", "org/second"],
        {"org/first": "hf_a.py", "org/other": "hf_b.py", "org/second": "hf_a.py"},
    ) == [
        {"adapter": "hf_a.py", "models": "org/first\norg/second"},
        {"adapter": "hf_b.py", "models": "org/other"},
    ]


def test_unknown_checkpoint_cannot_be_grouped() -> None:
    with pytest.raises(ValueError, match="no causal LM adapter"):
        group_models_by_adapter(["org/unknown"], {})


def test_cli_groups_the_weekly_list_using_the_registry() -> None:
    root = _SCRIPT.resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--list", "weekly", "--group-by-adapter"],
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    groups: dict[str, list[str]] = {
        entry["adapter"]: entry["models"].splitlines()
        for entry in json.loads(result.stdout)
    }
    assert {
        "google/gemma-4-12B-it",
        "google/gemma-4-E2B-it",
    } <= set(groups["hf_gemma4.py"])
    assert sorted(model for models in groups.values() for model in models) == sorted(
        read_models(root / "tests/model_lists/perf.yaml", "weekly")
    )


def test_trace_pilot_selects_only_the_requested_checkpoint() -> None:
    root = _SCRIPT.resolve().parents[2]
    checkpoint = "ibm-granite/granite-3.3-2b-instruct"
    command = [
        sys.executable,
        str(_SCRIPT),
        "--group-by-adapter",
        "--model",
        checkpoint,
    ]
    options = {**os.environ, "PYTHONPATH": str(root)}
    result = subprocess.run(
        [*command, "--list", "weekly"],
        env=options,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == [
        {"adapter": "hf_granite.py", "models": checkpoint}
    ]
    result = subprocess.run(
        [*command, "--list", "nightly"],
        env=options,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "not in nightly.models" in result.stderr


def test_cli_emits_only_nightly_models_in_file_order(tmp_path: Path) -> None:
    config = tmp_path / "perf.yaml"
    config.write_text(
        "nightly:\n  models:\n    - org/model-b\n    - org/model-a\n"
        "weekly:\n  models:\n    - org/weekly-only\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(config)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == ["org/model-b", "org/model-a"]


def test_cli_emits_only_weekly_models_with_list_weekly(tmp_path: Path) -> None:
    config: Path = tmp_path / "perf.yaml"
    config.write_text(
        "nightly:\n  models:\n    - org/nightly-only\n"
        "weekly:\n  models:\n    - org/weekly-b\n    - org/weekly-a\n",
        encoding="utf-8",
    )
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, str(_SCRIPT), str(config), "--list", "weekly"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == ["org/weekly-b", "org/weekly-a"]


@pytest.mark.parametrize(
    "contents",
    [
        "nightly: {models: [org/nightly-only]}",
        "weekly: {models: []}",
        "weekly: {models: [org/model-a, org/model-a]}",
    ],
)
def test_invalid_weekly_lists_fail(tmp_path: Path, contents: str) -> None:
    config: Path = tmp_path / "perf.yaml"
    config.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        read_models(config, "weekly")


def test_unknown_list_fails(tmp_path: Path) -> None:
    config: Path = tmp_path / "perf.yaml"
    config.write_text("nightly: {models: [org/model-a]}", encoding="utf-8")
    with pytest.raises(ValueError):
        read_models(config, "monthly")


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "[]",
        "weekly: {models: [org/weekly-only]}",
        "nightly: []",
        "nightly: {}",
        "nightly: {models: []}",
        "nightly: {models: org/model-a}",
        "nightly: {models: [org/model-a, null]}",
        "nightly: {models: [org/model-a, 42]}",
        "nightly: {models: [org/model-a, '']}",
        "nightly: {models: [' org/model-a ']}",
        "nightly: {models: [org/model-a, org/model-a]}",
    ],
)
def test_invalid_model_lists_fail(tmp_path: Path, contents: str) -> None:
    config = tmp_path / "perf.yaml"
    config.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        read_models(config)


@pytest.mark.parametrize("contents", ["nightly: [", "nightly: {models: []}"])
def test_cli_fails_without_emitting_a_matrix(tmp_path: Path, contents: str) -> None:
    config = tmp_path / "perf.yaml"
    config.write_text(contents, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(config)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "error:" in result.stderr
