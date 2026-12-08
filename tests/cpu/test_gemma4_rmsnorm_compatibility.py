# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 norm parity for HF and DeepSpec epsilon attribute layouts."""

import pytest
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from hf_adapters.hf_gemma4 import _patch_gemma4_rmsnorm


class _DSparkStyleRMSNorm(Gemma4RMSNorm):
    """Isolate the legacy epsilon layout from the globally patched HF class."""


@pytest.mark.parametrize("epsilon_attribute", ["variance_epsilon", "eps"])
@pytest.mark.parametrize("with_scale", [False, True])
@torch.no_grad()
def test_gemma4_norm(
    monkeypatch: pytest.MonkeyPatch, with_scale: bool, epsilon_attribute: str
) -> None:
    norm_cls: type[Gemma4RMSNorm] = (
        _DSparkStyleRMSNorm if epsilon_attribute == "eps" else Gemma4RMSNorm
    )
    norm = norm_cls(4, eps=1e-3, with_scale=with_scale)
    if with_scale:
        norm.weight.copy_(torch.linspace(0.5, 1.5, 4))
    hidden_states = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) * 1e-3
    expected: torch.Tensor = norm(hidden_states)
    if epsilon_attribute == "eps":
        norm.eps = norm.variance_epsilon
        del norm.variance_epsilon
    monkeypatch.setattr(norm_cls, "forward", norm_cls.forward)
    _patch_gemma4_rmsnorm(norm_cls)
    torch.testing.assert_close(norm(hidden_states), expected)
    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(hidden_states), expected)
