"""Check the scheduled and manually filtered model sets that Actions receives."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import model_registry as registry

_GENERATOR = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "scripts"
    / "generate_test_matrix.py"
)


def _matrices(tmp_path: Path, *args: str) -> dict[str, list[str]]:
    output = tmp_path / "output"
    output.write_text("")
    subprocess.run(
        [sys.executable, _GENERATOR, *args],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        key: json.loads(value)
        for key, value in (
            line.split("=", 1) for line in output.read_text().splitlines()
        )
    }


def test_daily_expands_only_two_card_smoke(tmp_path: Path) -> None:
    regression = _matrices(tmp_path)
    daily = _matrices(tmp_path, "--full-multicard-smoke")

    assert regression["multicard_smoke_matrix"] == registry.MULTICARD_SMOKE_PATHS
    assert daily["multicard_smoke_matrix"] == registry.ALL_CAUSAL_PATHS
    assert registry.MULTICARD_UNSHARDED_XFAILS.keys() <= set(
        daily["multicard_smoke_matrix"]
    )
    assert (
        daily["causal_matrix"] == regression["causal_matrix"] == registry.CAUSAL_PATHS
    )


def test_daily_can_target_a_nonrepresentative_checkpoint(tmp_path: Path) -> None:
    regression_models = set(registry.CAUSAL_PATHS) | set(registry.MULTICARD_SMOKE_PATHS)
    model = next(p for p in registry.ALL_CAUSAL_PATHS if p not in regression_models)
    daily = _matrices(tmp_path, "--full-multicard-smoke", "--only", model)
    assert daily["causal_matrix"] == daily["multicard_smoke_matrix"] == [model]


def test_daily_rejects_noncausal_dispatch_filter(tmp_path: Path) -> None:
    model = registry.EMBED_PATHS[0]
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _matrices(tmp_path, "--full-multicard-smoke", "--only", model)
    assert "eligible causal-LM paths" in exc.value.stderr
    assert model in exc.value.stderr
