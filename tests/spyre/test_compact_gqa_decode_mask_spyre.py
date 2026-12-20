"""Native GQA decode broadcasts a compact mask over query heads on Spyre."""

import pytest
import torch
import torch.nn.functional as F

from hf_adapters.hf_common import allocate_kv_cache_tensor, build_decode_mask

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


def _decode(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query, keys, values, attn_mask=mask, enable_gqa=True
    )


@pytest.mark.parametrize(
    "batch,heads,kv_heads,length,dtype",
    (
        (1, 8, 2, 512, torch.float16),
        (2, 8, 2, 1024, torch.bfloat16),
        (1, 32, 8, 8192, torch.bfloat16),
        (1, 32, 8, 32768, torch.float16),
        (2, 8, 2, 8192, torch.float16),
    ),
)
@torch.inference_mode()
def test_compact_gqa_decode_mask(
    batch: int, heads: int, kv_heads: int, length: int, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(643)
    width = 128
    shape = (batch, kv_heads, length, width)
    query = (
        torch.randn((batch, heads, 1, width), generator=generator).to(dtype).to("spyre")
    )
    keys = allocate_kv_cache_tensor(batch, kv_heads, length, width, dtype)
    values = allocate_kv_cache_tensor(batch, kv_heads, length, width, dtype)
    keys.copy_(torch.randn(shape, generator=generator).to(dtype))
    values.copy_(torch.randn(shape, generator=generator).to(dtype))
    mask = build_decode_mask(
        batch, length, length // 2 + 17, torch.arange(batch) * 16 + 7, dtype=dtype
    )
    expected = _decode(query.cpu(), keys.cpu(), values.cpu(), mask).float()
    expanded = mask.expand(batch, heads, 1, length).contiguous()
    compiled = torch.compile(_decode, fullgraph=True, dynamic=False)

    compact_out = compiled(query, keys, values, mask.to("spyre")).cpu().float()
    expanded_out = compiled(query, keys, values, expanded.to("spyre")).cpu().float()

    torch.testing.assert_close(compact_out, expanded_out, rtol=0.01, atol=0.001)
    for actual in (compact_out, expanded_out):
        cosine = F.cosine_similarity(actual, expected, dim=-1)
        assert (cosine > 0.999).all().item()
