"""Check the device scatter and the layout handoff to Qwen prefill chunks."""

import pytest
import torch
import torch_spyre  # noqa: F401

from hf_adapters._qwen_vision import _scatter_image_features
from hf_adapters.hf_common import to_default_device_layout

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("width", (2048, 2560))
@pytest.mark.parametrize("batch,chunks", ((1, 1), (2, 2)))
def test_qwen_image_scatter_matches_host(
    dtype: torch.dtype, width: int, batch: int, chunks: int
) -> None:
    chunk_size = 128
    tokens = chunk_size * chunks
    generator = torch.Generator().manual_seed(9)
    input_ids = torch.zeros(batch, tokens, dtype=torch.long)
    input_ids[0, chunk_size - 1] = 1
    if batch == 2:
        input_ids[0, chunk_size : chunk_size + 5] = 1
        input_ids[1, 64:141] = 1
    text = torch.randn(batch, tokens, width, dtype=dtype, generator=generator)
    features = torch.randn(int(input_ids.sum()), width, generator=generator)
    image_mask = input_ids == 1
    slot_indices = (image_mask.flatten().cumsum(0) - 1).view_as(image_mask)
    for start in range(0, tokens, chunk_size):
        rows = slice(start, start + chunk_size)
        text_spyre = to_default_device_layout(text[:, rows].contiguous().to("spyre"))
        mask = image_mask[:, rows]
        chunk_features = features[slot_indices[:, rows][mask]]
        expected = text_spyre.cpu().masked_scatter(
            mask.unsqueeze(-1), chunk_features.to(dtype)
        )
        chunk = to_default_device_layout(
            _scatter_image_features(mask, text_spyre, chunk_features)
        )
        assert chunk.device == text_spyre.device
        reference = to_default_device_layout(expected.to("spyre"))
        torch.testing.assert_close(chunk.cpu(), reference.cpu(), rtol=0, atol=0)
