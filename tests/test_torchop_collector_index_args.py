"""Index arguments must reach the op-test YAML whole.

``TorchOpCollector._process_scalar_arg`` turns a captured ``getitem`` index into a
YAML ``py:`` / ``value:`` entry that torch-spyre's harness evaluates and replays as
``x[<index>]``. ``key[:, h]`` captures the index ``(slice(None, None, None), h)``; the
collector used to keep only the ints and write ``py: (h,)``, so the test ran
``key[h]`` instead (torch-spyre#6326). Bare slices (``x[:n]``) and tuples without
ints (``w[..., None]``) were written as ``value:`` strings.

CPU only: ``pytest --noconftest tests/test_torchop_collector_index_args.py``
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_TORCHOP_YAML = (
    Path(__file__).resolve().parents[1]
    / "utils"
    / "model_ops"
    / "utils"
    / "torchop_yaml.py"
)

# Evaluates a ``py:`` entry the way torch-spyre's restricted parser does.
_PY_NAMES = {"__builtins__": {}, "slice": slice, "None": None, "Ellipsis": Ellipsis}


@pytest.fixture(scope="module")
def collector():
    spec = importlib.util.spec_from_file_location("_torchop_yaml_idx", _TORCHOP_YAML)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TorchOpCollector


@pytest.mark.parametrize(
    "index",
    [
        (slice(None, None, None), 5),  # key[:, h]
        slice(None, 8, None),  # x[:n]
        slice(0, 1, None),  # x[t : t + 1]
        (Ellipsis, None),  # w[..., None]
        (Ellipsis, slice(None, 128, None)),  # x[..., :128]
        (slice(None, None, None), None, slice(None, None, None)),  # x[:, None, :]
        (slice(None, None, None), slice(-1, None, None), 3),
    ],
)
def test_index_is_recorded_whole_as_py(collector, index):
    result = collector._process_scalar_arg(index, "torch.getitem")

    assert not result.skip_this_node
    assert result.yaml_input == {"py": str(index)}
    assert result.yaml_input_norm == {"py": str(index)}
    assert eval(result.yaml_input["py"], _PY_NAMES) == index
    assert result.san_arg == index


def test_replayed_index_selects_what_the_model_selected(collector):
    key = torch.arange(4 * 8 * 256).reshape(4, 8, 256)
    index = (slice(None, None, None), 2)

    entry = collector._process_scalar_arg(index, "torch.getitem").yaml_input["py"]

    torch.testing.assert_close(key[eval(entry, _PY_NAMES)], key[:, 2])


@pytest.mark.parametrize(
    "arg, expected",
    [
        (3, {"value": 3}),
        ((0, 1), {"value": "(0, 1)"}),
        (None, {"value": None}),
        (torch.float16, {"value": "torch.float16"}),
    ],
)
def test_non_index_scalars_are_unchanged(collector, arg, expected):
    assert collector._process_scalar_arg(arg, "torch.getitem").yaml_input == expected


def test_getitem_case_from_compiled_graph_keeps_the_slice(collector, monkeypatch):
    monkeypatch.setattr(collector, "test_cases_yaml", [])
    monkeypatch.setattr(collector, "test_cases_norm_yaml", [])
    monkeypatch.setattr(collector, "op_param_map", {})
    monkeypatch.setattr(collector, "test_case_count", {})

    def fn(key):
        return key[:, 5] * 2

    # Test cases are only emitted for non-CPU float16 tensors; "meta" gives the
    # collector that shape without a device.
    key = torch.ones(4, 8, 256, dtype=torch.float16, device="meta")
    torch._dynamo.reset()
    with collector():
        torch.compile(fn, backend="inductor")(key)

    cases = [
        c
        for c in collector.test_cases_yaml
        if c.get("name", c.get("op")) == "torch.getitem"
    ]
    assert cases, "no torch.getitem case was emitted"
    args = cases[0].get("sample_inputs_func", {}).get("args") or cases[0]["inputs"]
    assert args[1] == {"py": "(slice(None, None, None), 5)"}
