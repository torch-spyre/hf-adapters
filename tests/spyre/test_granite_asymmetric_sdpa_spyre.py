"""Granite's padded Q/K and native-width V work with cached SDPA on Spyre."""

import pytest
import torch
import torch.nn.functional as F

from hf_adapters.hf_common import (
    DenseAttention,
    allocate_kv_cache_tensor,
    build_decode_mask,
    build_prefill_mask,
    make_cache_index,
)

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("batch", (1, 2))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@torch.no_grad()
def test_granite_asymmetric_cached_sdpa(batch: int, dtype: torch.dtype) -> None:
    query_heads, kv_heads, key_dim, value_dim = 32, 8, 128, 64
    prefill_length, capacity = 64, 128
    scale = value_dim**-0.5
    cpu_k = torch.zeros(batch, kv_heads, capacity, key_dim, dtype=dtype)
    cpu_v = torch.zeros(batch, kv_heads, capacity, value_dim, dtype=dtype)
    spyre_k = allocate_kv_cache_tensor(batch, kv_heads, capacity, key_dim, dtype)
    spyre_v = allocate_kv_cache_tensor(batch, kv_heads, capacity, value_dim, dtype)
    attention = torch.compile(DenseAttention(scale), dynamic=False, fullgraph=True)
    rng = torch.Generator().manual_seed(1739)
    for start, length in ((0, prefill_length), (64, 1), (65, 1), (66, 1)):
        query = (
            torch.randint(
                -64, 64, (batch, query_heads, length, key_dim), generator=rng
            ).to(dtype)
            / 64
        )
        key = (
            torch.randint(
                -64, 64, (batch, kv_heads, length, key_dim), generator=rng
            ).to(dtype)
            / 64
        )
        value = (
            torch.randint(
                -64, 64, (batch, kv_heads, length, value_dim), generator=rng
            ).to(dtype)
            / 64
        )
        slots = make_cache_index(start, length)
        cpu_k.index_copy_(2, slots, key)
        cpu_v.index_copy_(2, slots, value)
        if start == 0:
            mask = build_prefill_mask(batch, length, prefill_length, 0, dtype=dtype)
            cpu_k_input, cpu_v_input = (
                cpu_k[:, :, :prefill_length],
                cpu_v[:, :, :prefill_length],
            )
            spyre_k_input = spyre_k[:, :, :prefill_length]
            spyre_v_input = spyre_v[:, :, :prefill_length]
        else:
            mask = build_decode_mask(batch, capacity, start, 0, dtype=dtype)
            mask = mask.expand(batch, query_heads, 1, capacity).contiguous()
            cpu_k_input, cpu_v_input = cpu_k, cpu_v
            spyre_k_input, spyre_v_input = spyre_k, spyre_v
        expected = F.scaled_dot_product_attention(
            query.float(),
            cpu_k_input.float(),
            cpu_v_input.float(),
            mask.float(),
            scale=scale,
            enable_gqa=True,
        )
        output, _, _ = attention(
            query.to("spyre"),
            key.to("spyre"),
            value.to("spyre"),
            mask.to("spyre"),
            spyre_k_input,
            spyre_v_input,
            slots.to("spyre"),
        )
        torch.testing.assert_close(
            output.cpu().float(), expected, atol=0.012, rtol=0.025
        )
        torch.testing.assert_close(spyre_k.cpu(), cpu_k, atol=0, rtol=0)
        torch.testing.assert_close(spyre_v.cpu(), cpu_v, atol=0, rtol=0)
