from pathlib import Path

import pytest
import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLTextConfig,
    Qwen2_5_VLVisionConfig,
)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLRotaryEmbedding,
    rotate_half,
)

from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText
from hf_adapters.hf_common import apply_rope_matmul
from hf_adapters.hf_qwen2_5_vision_mm import _make_multimodal_rope
from tests.cpu.conftest import _set_rope_dtype, _unwrap_compiled_blocks


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("padded_head_dim", [None, 256])
def test_qwen2_5_vision_rotary_matches_stock(
    multimodal: bool, padded_head_dim: int | None
) -> None:
    config = Qwen2_5_VLTextConfig(hidden_size=256, num_attention_heads=2)
    stock = Qwen2_5_VLRotaryEmbedding(config)
    rope = _make_multimodal_rope(stock, padded_head_dim)
    rope.set_dtype(torch.float32)
    positions = torch.tensor([[0, 1, 2], [2, 4, 6]])
    if multimodal:
        positions = torch.stack((positions, positions + 1, positions + 3))
    query = torch.randn(2, 2, 3, 128)
    cos, sin = stock(query, positions)
    expected = query * cos[:, None] + rotate_half(query) * sin[:, None]
    if padded_head_dim is not None:
        query = torch.cat(
            [torch.nn.functional.pad(half, (0, 64)) for half in query.chunk(2, dim=-1)],
            dim=-1,
        )
    actual = apply_rope_matmul(query, rope(query, positions))
    if padded_head_dim is not None:
        halves = actual.chunk(2, dim=-1)
        for half in halves:
            torch.testing.assert_close(half[..., 64:], torch.zeros_like(half[..., 64:]))
        actual = torch.cat([half[..., :64] for half in halves], dim=-1)
    torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_qwen2_5_vision_short_text_prompt(tmp_path: Path) -> None:
    torch.manual_seed(5)
    config = Qwen2_5_VLConfig(
        text_config=Qwen2_5_VLTextConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
        ),
        vision_config=Qwen2_5_VLVisionConfig(
            depth=1,
            hidden_size=128,
            intermediate_size=256,
            num_heads=1,
            out_hidden_size=128,
            fullatt_block_indexes=[0],
        ),
    )
    stock = Qwen2_5_VLForConditionalGeneration(config).eval()
    stock.save_pretrained(tmp_path)
    input_ids = torch.tensor([[5, 6, 7]])
    attention_mask = torch.ones_like(input_ids)
    expected = stock.generate(
        input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=2
    )

    model = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    _set_rope_dtype(model, torch.float32)
    _unwrap_compiled_blocks(model)
    actual = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=2,
    )
    torch.testing.assert_close(actual, expected)
