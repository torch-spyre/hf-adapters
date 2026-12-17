"""Exercise the build action's environment selection without Spyre hardware or torch."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_ACTION = (
    Path(__file__).resolve().parents[1]
    / ".github/actions/build-hf-adapters/action.yaml"
)


# Stand-in for the parts of torch the action's backend probe touches.
_FAKE_TORCH: str = """\
import types

_device_types: set[str] = {"cpu"}


def device(name: str) -> str:
    if name not in _device_types:
        raise RuntimeError(
            "Expected one of cpu, cuda, ... device type at start of device string: "
            + name
        )
    return name


def _rename_privateuse1_backend(name: str) -> None:
    _device_types.add(name)


utils = types.SimpleNamespace(rename_privateuse1_backend=_rename_privateuse1_backend)
"""


def _step_script(name: str) -> str:
    action: dict[str, Any] = yaml.safe_load(_ACTION.read_text())
    step: dict[str, Any] = next(
        step for step in action["runs"]["steps"] if step["name"] == name
    )
    script: str = step["run"]
    return script


def _build_script() -> str:
    script = _step_script("Build hf-adapters")
    # Skip runner shell initialization and diagnostics, which require the image.
    return script[script.index("# Build group flags") :]


def _run_build(
    tmp_path: Path,
    *,
    matching_pin: bool = True,
    pinned: bool = True,
    prebaked: bool = False,
    cached: bool = False,
    broken_install: bool = False,
    custom_project_env: bool = False,
    use_local_oot_framework: bool = False,
    fail_first_lock: bool = False,
    timed_out_fetches: int = 0,
) -> subprocess.CompletedProcess[str]:
    image_env = tmp_path / "image-env"
    project_env = tmp_path / ("custom-env" if custom_project_env else ".venv")
    action_path = tmp_path / "action"
    action_path.mkdir()
    # Each simulated environment has a stand-in torch that, like PyTorch,
    # rejects "spyre" until a backend registers it, so the test runs without
    # torch. The stub torch_spyre that registers it on import is importable only
    # once the environment's backend marker is installed.
    for environment in (image_env, project_env):
        (environment / "bin").mkdir(parents=True)
        (environment / "lib").mkdir()
        (environment / "lib/torch.py").write_text(_FAKE_TORCH)
        (environment / "site-packages").mkdir()
        (environment / "site-packages/torch_spyre.py").write_text(
            'import torch\ntorch.utils.rename_privateuse1_backend("spyre")\n'
        )
        python = environment / "bin/python"
        python.write_text(
            # -S: skip site/.pth so an installed torch_spyre cannot shadow the stub.
            f"#!{sys.executable} -S\n"
            "import sys\n"
            "from pathlib import Path\n"
            "here = Path(__file__).resolve().parent\n"
            'sys.path.insert(0, str(here.parent / "lib"))\n'
            'if (here / "torch-spyre-installed").exists():\n'
            '    sys.path.insert(0, str(here.parent / "site-packages"))\n'
            "exec(sys.argv[2])\n"
        )
        python.chmod(0o755)
    (image_env / "bin/torch-spyre-installed").touch()
    if cached:
        (action_path / "torch_spyre_wheel_cache.sh").write_text(
            'uv sync --frozen "$@" --no-install-package torch-spyre\n'
            'touch "$PROJECT_ENV/bin/torch-spyre-installed"\n'
            'echo hit > "$TS_WHEEL_CACHE_STATUS_FILE"\n'
        )
    env: dict[str, str] = {
        **os.environ,
        "VIRTUAL_ENV": str(image_env),
        "PROJECT_ENV": str(project_env),
        "CLONED_HF_ADAPTERS_DIR": str(tmp_path),
        "GITHUB_ACTION_PATH": str(action_path),
        "TORCH_SPYRE_SHA": "pin" if pinned else "",
        "USE_LOCAL_OOT_FRAMEWORK": str(use_local_oot_framework).lower(),
        "FAIL_FIRST_LOCK": str(fail_first_lock).lower(),
        "TIMED_OUT_FETCHES": str(timed_out_fetches),
        "BAKED_SHA_FOR_TEST": "pin" if matching_pin else "old",
        "PREBAKED_IMAGE": str(prebaked).lower(),
        "UV_GROUPS": "dev spyre test",
        "BROKEN_INSTALL": str(broken_install).lower(),
        "COMMAND_LOG": str(tmp_path / "commands.log"),
        "UV_NO_SYNC": "1",
    }
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    if custom_project_env:
        env["UV_PROJECT_ENVIRONMENT"] = str(project_env)
    fake_commands = r"""
cd() {
  if [[ "$1" == /home/senuser/torch-spyre ]]; then
    builtin cd "$CLONED_HF_ADAPTERS_DIR"
  else
    builtin cd "$@"
  fi
}
git() {
  echo "git $*" >> "$COMMAND_LOG"
  if [[ "$1 $2" == 'rev-parse HEAD' ]]; then echo "$BAKED_SHA_FOR_TEST"; fi
}
uv() {
  echo "uv $*" >> "$COMMAND_LOG"
  if [[ "$1" == sync && "$BROKEN_INSTALL" == false ]]; then
    if [[ " $* " == *' --active '* ]]; then
      touch "$VIRTUAL_ENV/bin/torch-spyre-installed"
    elif [[ " $* " != *' --no-install-package torch-spyre '* ]]; then
      touch "$PROJECT_ENV/bin/torch-spyre-installed"
    fi
  fi
}
timeout() {
  echo "timeout $*" >> "$COMMAND_LOG"
  if [[ "$1" == --kill-after=* ]]; then shift; fi
  shift
  if [[ "$1 $2" == 'git fetch' && "$TIMED_OUT_FETCHES" -gt 0 ]]; then
    TIMED_OUT_FETCHES=$((TIMED_OUT_FETCHES - 1))
    return 124
  fi
  if [[ "$1" == uv && "$FAIL_FIRST_LOCK" == true && ! -e "$PROJECT_ENV/first-lock-attempt" ]]; then
    touch "$PROJECT_ENV/first-lock-attempt"
    return 124
  fi
  "$@"
}
export -f uv
"""
    return subprocess.run(
        ["bash", "-eo", "pipefail", "-c", fake_commands + _build_script()],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("custom_project_env", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_matching_pin_installs_backend_in_project_environment(
    tmp_path: Path, cached: bool, custom_project_env: bool
) -> None:
    result = _run_build(tmp_path, cached=cached, custom_project_env=custom_project_env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Spyre backend registered: spyre" in result.stdout
    commands = (tmp_path / "commands.log").read_text()
    assert "git fetch" not in commands
    project_env = tmp_path / ("custom-env" if custom_project_env else ".venv")
    assert (project_env / "bin/torch-spyre-installed").exists()
    expected_python = (
        str(project_env / "bin/python") if custom_project_env else ".venv/bin/python"
    )
    assert f"uv pip show --python {expected_python} torch torch-spyre" in commands
    assert "SETUP-TIMING phase=ts-pin" in result.stdout
    assert "status=matched" in result.stdout
    expected_total: str = "hit" if cached else "off"
    assert f"status={expected_total}" in result.stdout
    assert "status=baked" not in result.stdout


@pytest.mark.parametrize("timed_out_fetches", [0, 1, 2, 3])
def test_nonmatching_pin_bounds_fetches(tmp_path: Path, timed_out_fetches: int) -> None:
    result = _run_build(
        tmp_path, matching_pin=False, timed_out_fetches=timed_out_fetches
    )
    commands = (tmp_path / "commands.log").read_text().splitlines()
    assert commands.count(
        "timeout --kill-after=10s 120s git fetch --tags --force origin pin"
    ) == (1 if timed_out_fetches == 0 else 2)
    assert commands.count(
        "timeout --kill-after=10s 300s git fetch --tags --force origin"
    ) == int(timed_out_fetches >= 2)
    if timed_out_fetches == 3:
        assert result.returncode == 124, result.stdout + result.stderr
        assert "git checkout --force pin" not in commands
        return
    assert result.returncode == 0, result.stdout + result.stderr
    checkout = commands.index("git checkout --force pin")
    sync = commands.index(
        "timeout --kill-after=10s 120s git submodule sync --recursive"
    )
    update = commands.index(
        "timeout --kill-after=10s 300s git submodule update --init --recursive --force"
    )
    assert checkout < sync < update
    assert "Spyre backend registered: spyre" in result.stdout
    assert "status=fetched" in result.stdout


@pytest.mark.parametrize("fail_first_lock", [False, True])
def test_weekly_build_resolves_local_framework_after_pin(
    tmp_path: Path, fail_first_lock: bool
) -> None:
    result = _run_build(
        tmp_path,
        matching_pin=False,
        use_local_oot_framework=True,
        fail_first_lock=fail_first_lock,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "::warning::" not in result.stdout
    commands = (tmp_path / "commands.log").read_text().splitlines()
    checkout = commands.index("git checkout --force pin")
    local_framework = commands.index(
        "uv add --frozen --group models-ops /home/senuser/torch-spyre/tests/oot_framework"
    )
    lock = "uv add --no-sync torch-spyre /home/senuser/torch-spyre"
    assert checkout < local_framework < commands.index(lock)
    assert commands.count(f"timeout 300s {lock}") == (2 if fail_first_lock else 1)


@pytest.mark.parametrize(
    ("prebaked", "pinned", "warning"),
    [
        (True, True, "prebaked_image=true ignores use_local_oot_framework=true"),
        (
            False,
            False,
            "use_local_oot_framework=true requires a nonempty torch_spyre_sha",
        ),
    ],
)
def test_local_framework_warns_when_ignored(
    tmp_path: Path, prebaked: bool, pinned: bool, warning: str
) -> None:
    result = _run_build(
        tmp_path, prebaked=prebaked, pinned=pinned, use_local_oot_framework=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"::warning::{warning}" in result.stdout
    assert "/tests/oot_framework" not in (tmp_path / "commands.log").read_text()


def test_unpinned_mode_installs_and_checks_project_backend(tmp_path: Path) -> None:
    result = _run_build(tmp_path, pinned=False)
    assert result.returncode == 0, result.stdout + result.stderr
    commands = (tmp_path / "commands.log").read_text()
    assert "uv lock --upgrade-package torch-spyre" in commands
    assert "Spyre backend registered: spyre" in result.stdout


def test_prebaked_mode_preserves_and_checks_image_environment(tmp_path: Path) -> None:
    result = _run_build(tmp_path, prebaked=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / ".venv/bin/torch-spyre-installed").exists()
    assert "Spyre backend registered: spyre" in result.stdout
    commands = (tmp_path / "commands.log").read_text()
    assert "uv add" not in commands
    assert "uv sync --active" in commands
    assert (
        f"uv pip show --python {tmp_path}/image-env/bin/python torch torch-spyre"
        in commands
    )


def _run_resolve_clone_dir(
    tmp_path: Path, *, clone_dir: str | None
) -> tuple[subprocess.CompletedProcess[str], str]:
    """The clone-directory step under the runner's `set -u`, and what it published to GITHUB_ENV."""
    github_env = tmp_path / "github_env"
    github_env.touch()
    env: dict[str, str] = {
        **os.environ,
        "GITHUB_ENV": str(github_env),
        "GITHUB_WORKSPACE": str(tmp_path / "workspace"),
    }
    env.pop("CLONED_HF_ADAPTERS_DIR", None)
    if clone_dir is not None:
        env["CLONED_HF_ADAPTERS_DIR"] = clone_dir
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _step_script("Resolve the clone directory")],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, github_env.read_text()


def test_an_unset_clone_directory_defaults_to_the_workspace(tmp_path: Path) -> None:
    result, published = _run_resolve_clone_dir(tmp_path, clone_dir=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert published.strip() == f"CLONED_HF_ADAPTERS_DIR={tmp_path / 'workspace'}"


def test_a_callers_clone_directory_is_left_alone(tmp_path: Path) -> None:
    result, published = _run_resolve_clone_dir(tmp_path, clone_dir="/home/senuser/own")
    assert result.returncode == 0, result.stdout + result.stderr
    assert published == ""
    assert "/home/senuser/own" in result.stdout


def test_missing_project_backend_fails_setup(tmp_path: Path) -> None:
    result = _run_build(tmp_path, broken_install=True)
    assert result.returncode != 0
    assert "No module named 'torch_spyre'" in result.stderr
    assert "uv pip freeze" not in (tmp_path / "commands.log").read_text()
