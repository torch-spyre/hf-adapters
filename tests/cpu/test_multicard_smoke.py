# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the torchrun worker's verdict without a device or checkpoint."""

from unittest.mock import Mock

import pytest
import torch

import hf_adapters
from hf_adapters.spyre_tensor_parallel import SPYRE_COLWISE, SPYRE_REPLICATED_LINEAR
from scripts import run_multicard_smoke
from tests import _tokenizer_helpers, conftest
from tests.model_registry import CAUSAL_LM_MODELS

_KNOWN = CAUSAL_LM_MODELS["ministral3_8b"]["path"]
_OTHER = "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize(
    "path,ci,world_size,shards,expected,exit_code",
    [
        (_KNOWN, False, 2, (), "FAIL", 1),
        (_KNOWN, True, 2, (), "XFAIL", 0),
        (_OTHER, True, 2, (), "FAIL", 1),
        (_KNOWN, True, 2, (1,), "FAIL", 1),
        (_OTHER, True, 2, (1, 2), "FAIL", 1),
        (_OTHER, True, 2, (2, 2), "PASS", 0),
        (_KNOWN, True, 2, (2,), "XPASS", 0),
        (_KNOWN, True, 1, (), "PASS", 0),
    ],
)
def test_multicard_smoke_verdict(
    monkeypatch, capsys, path, ci, world_size, shards, expected, exit_code
):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("LOCAL_RANK", "0")
    model = torch.nn.Module()
    for index, size in enumerate(shards):
        layer = torch.nn.Linear(1, 1)
        layer._hf_device_mesh = Mock(size=Mock(return_value=size))
        layer._hf_tp_plan = SPYRE_COLWISE
        model.add_module(str(index), layer)
    if path == _OTHER:
        # A replicated module carries a mesh even when no weight was sharded.
        model.head = torch.nn.Linear(1, 1)
        model.head._hf_device_mesh = Mock(size=Mock(return_value=world_size))
        model.head._hf_tp_plan = SPYRE_REPLICATED_LINEAR

    model.generate = Mock(return_value=torch.tensor([[1, 2, 3]]))
    loader = Mock()
    loader.from_pretrained.return_value = model
    monkeypatch.setattr(hf_adapters, "AutoSpyreModelForCausalLM", loader, raising=False)
    tokenizer = Mock()
    tokenizer.decode.return_value = " Paris"
    tokenizer.encode.return_value = [2, 3]
    monkeypatch.setattr(
        _tokenizer_helpers, "load_tokenizer_common", Mock(return_value=tokenizer)
    )
    monkeypatch.setattr(
        conftest,
        "encode_generation_inputs",
        Mock(return_value={"input_ids": torch.tensor([[1]])}),
    )

    args = ["--model", path]
    if ci:
        args.append("--ci-xfail")
    with pytest.raises(SystemExit) as exc:
        run_multicard_smoke.main(args)
    assert exc.value.code == exit_code
    output = capsys.readouterr().out
    assert f"Status     : {expected}" in output
    if expected in ("FAIL", "XFAIL"):
        assert "WORLD_SIZE=2" in output
        model.generate.assert_not_called()


def test_ci_does_not_xfail_unrelated_load_errors(monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    loader = Mock()
    loader.from_pretrained.side_effect = OSError("checkpoint unavailable")
    monkeypatch.setattr(hf_adapters, "AutoSpyreModelForCausalLM", loader, raising=False)
    with pytest.raises(SystemExit) as exc:
        run_multicard_smoke.main(["--model", _KNOWN, "--ci-xfail"])
    assert exc.value.code == 1
    assert "checkpoint unavailable" in capsys.readouterr().out
