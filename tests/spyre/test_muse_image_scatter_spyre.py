"""Verify the Muse Glimmer 30B text-width image injection on device."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_spyre  # noqa: F401
from transformers import PreTrainedModel

from hf_adapters import hf_muse_glimmer, hf_muse_glimmer_mm
from hf_adapters.hf_common import to_default_device_layout

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_muse_image_scatter_matches_stock(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden_size = 6656
    model = Mock(
        spec=PreTrainedModel, config=SimpleNamespace(image_token_id=1, video_token_id=2)
    )
    ids = torch.zeros(2, 256, dtype=torch.long)
    ids[0, 127:130] = 1
    ids[1, 128:192] = 1
    rng = torch.Generator().manual_seed(31)
    text = to_default_device_layout(
        torch.randn(2, 256, hidden_size, dtype=dtype, generator=rng).to("spyre")
    )
    features = torch.randn(67, hidden_size, dtype=dtype, generator=rng).to("spyre")

    def embed(model: PreTrainedModel, input_ids: torch.Tensor) -> torch.Tensor:
        return text

    monkeypatch.setattr(hf_muse_glimmer_mm, "embed_text_tokens", embed)
    expected = text.cpu().masked_scatter((ids == 1).unsqueeze(-1), features.cpu())
    result = hf_muse_glimmer_mm._embed_and_scatter(model, ids, features)

    assert result.device == text.device
    for start in (0, 128):
        rows = slice(start, start + 128)
        chunk = hf_muse_glimmer._to_decoder_layout(result[:, rows])
        reference = hf_muse_glimmer._to_decoder_layout(
            expected[:, rows].contiguous().to("spyre")
        )
        torch.testing.assert_close(chunk.cpu(), reference.cpu(), rtol=0, atol=0)
