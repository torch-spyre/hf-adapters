# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled decode must broadcast each batch row across all local heads."""

import pytest
import torch
import torch.nn.functional as F

from hf_adapters.hf_common import allocate_kv_cache_tensor, build_decode_mask
from hf_adapters.hf_gpt_oss import _sink_attention


@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@pytest.mark.parametrize("with_sinks", [False, True], ids=["sdpa", "gpt_oss"])
@torch.inference_mode()
def test_compact_decode_mask(with_sinks: bool) -> None:
    # Different left padding, a shared unwritten tail and multiple KV tiles.
    batch, heads, kv_heads, length, width = 2, 16, 4, 1024, 128
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(643)
    q = torch.randn(batch, heads, 1, width, generator=generator).to(dtype)
    mask = build_decode_mask(batch, length, 721, torch.tensor([7, 513]), dtype=dtype)

    def cache() -> torch.Tensor:
        t = allocate_kv_cache_tensor(batch, kv_heads, length, width, dtype)
        t.copy_(torch.randn(t.shape, generator=generator).to(dtype))
        return t

    k, v = cache(), cache()
    sinks = torch.randn(heads, generator=generator).to(dtype)

    def decode(q, k, v, mask, sinks):
        if with_sinks:
            return _sink_attention(q, k, v, mask, sinks, width**-0.5, kv_heads)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

    # Independent reference: one score row per query head, with the optional
    # sink included in the softmax denominator but contributing no value.
    keys = k.cpu().float().repeat_interleave(heads // kv_heads, dim=1)
    values = v.cpu().float().repeat_interleave(heads // kv_heads, dim=1)
    scores = q.float() @ keys.transpose(-2, -1) * width**-0.5 + mask.float()
    if with_sinks:
        sink = sinks.float().view(1, heads, 1, 1).expand(batch, -1, -1, -1)
        scores = torch.cat((scores, sink), dim=-1)
    expected = scores.softmax(dim=-1)[..., :length] @ values

    compiled = torch.compile(decode, fullgraph=True, dynamic=False)
    actual = compiled(q.to("spyre"), k, v, mask.to("spyre"), sinks.to("spyre"))
    cosine = F.cosine_similarity(actual.cpu().float(), expected, dim=-1)
    assert (cosine > 0.999).all()
