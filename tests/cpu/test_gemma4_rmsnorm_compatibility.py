# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 norm compatibility with stock HF and private DSpark attributes."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from hf_adapters.hf_gemma4 import _patch_gemma4_rmsnorm


class _LegacyDSparkRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, with_scale: bool) -> None:
        super().__init__()
        self.eps = 1e-3
        self.with_scale = with_scale
        self.weight = (
            torch.nn.Parameter(torch.linspace(0.5, 1.5, hidden_size))
            if with_scale
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states,
            (hidden_states.shape[-1],),
            weight=self.weight,
            eps=self.eps,
        )


@pytest.mark.parametrize("with_scale", [False, True])
@torch.no_grad()
def test_stock_gemma4_norm(monkeypatch: pytest.MonkeyPatch, with_scale: bool) -> None:
    norm = Gemma4RMSNorm(4, eps=1e-3, with_scale=with_scale)
    if with_scale:
        norm.weight.copy_(torch.linspace(0.5, 1.5, 4))
    hidden_states = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) * 1e-3
    expected: torch.Tensor = norm(hidden_states)
    monkeypatch.setattr(Gemma4RMSNorm, "forward", Gemma4RMSNorm.forward)
    _patch_gemma4_rmsnorm(Gemma4RMSNorm)
    torch.testing.assert_close(norm(hidden_states), expected)
    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(hidden_states), expected)


@pytest.mark.parametrize("with_scale", [False, True])
@torch.no_grad()
def test_dspark_eps_norm(monkeypatch: pytest.MonkeyPatch, with_scale: bool) -> None:
    norm = _LegacyDSparkRMSNorm(4, with_scale=with_scale)
    hidden_states = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) * 1e-3
    expected: torch.Tensor = norm(hidden_states)
    monkeypatch.setattr(_LegacyDSparkRMSNorm, "forward", _LegacyDSparkRMSNorm.forward)
    _patch_gemma4_rmsnorm(_LegacyDSparkRMSNorm)
    torch.testing.assert_close(norm(hidden_states), expected)
    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(hidden_states), expected)
