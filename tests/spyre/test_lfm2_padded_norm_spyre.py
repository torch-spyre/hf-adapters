# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Padded LFM2 head normalization must retain stock FP32 arithmetic on Spyre."""

import pytest
import torch
from transformers.models.lfm2.modeling_lfm2 import Lfm2RMSNorm

from hf_adapters.hf_lfm2 import _PaddedHeadRMSNorm


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_padded_head_norm_matches_hf_at_large_magnitude(dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    norm = Lfm2RMSNorm(64, eps=1e-5).to(dtype=dtype).eval()
    norm.weight.uniform_(0.5, 1.5)
    active = (torch.randn(1, 64, 4, 64) * 300).to(dtype)
    # Run stock HF before moving the padded module to the accelerator.
    reference: torch.Tensor = norm(active)
    padded = torch.zeros(1, 64, 4, 128, dtype=dtype)
    padded[..., :32] = active[..., :32]
    padded[..., 64:96] = active[..., 32:]

    prepared = _PaddedHeadRMSNorm(norm, 64, 128).to("spyre")
    compiled = torch.compile(prepared, dynamic=False, fullgraph=True)
    result: torch.Tensor = compiled(padded.to("spyre")).cpu()
    actual = torch.cat((result[..., :32], result[..., 64:96]), dim=-1)
    assert torch.isfinite(actual).all()
    # Spyre reductions can differ by a few low-precision ULPs. This bound
    # still rejects the old FP16 path's overflow-induced all-zero output.
    tolerance = 0.005 if dtype == torch.float16 else 0.02
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)
