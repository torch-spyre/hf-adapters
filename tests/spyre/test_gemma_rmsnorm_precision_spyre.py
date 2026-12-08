# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gemma's compiled unit-offset RMSNorm must preserve stock FP32 arithmetic."""

import pytest
import torch
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

from hf_adapters._gemma_commons import patch_gemma_rmsnorm


@pytest.mark.parametrize("norm_class", [Gemma2RMSNorm, Gemma3RMSNorm])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_compiled_gemma_norm_matches_stock_hf(
    norm_class: type[Gemma2RMSNorm | Gemma3RMSNorm],
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(17)
    norm = norm_class(128, eps=1e-6).to(dtype=dtype).eval()
    norm.weight.uniform_(-0.5, 0.5)
    inputs = (torch.randn(1, 64, 128) * 300).to(dtype)
    reference: torch.Tensor = norm(inputs)
    # Register the original method with pytest before the global adapter patch.
    monkeypatch.setattr(norm_class, "forward", norm_class.forward)
    patch_gemma_rmsnorm(norm_class)
    compiled = torch.compile(norm.to("spyre"), dynamic=False, fullgraph=True)
    actual: torch.Tensor = compiled(inputs.to("spyre")).cpu()
    assert torch.isfinite(actual).all()
    # Allow native reduction rounding while rejecting FP16 square overflow.
    tolerance = 0.005 if dtype == torch.float16 else 0.02
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)
