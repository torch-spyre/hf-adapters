"""Offline parity for image and text generation through the Qwen3-VL adapter."""

from pathlib import Path

import pytest
import torch
from transformers import Qwen3VLForConditionalGeneration

from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText
from tests.cpu.test_qwen3_vl_embedding import _config, _eager


@pytest.mark.parametrize("with_image", [True, False])
@torch.inference_mode()
def test_qwen3_vl_generation_matches_stock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_image: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.manual_seed(19)
    config = _config()
    config.text_config.use_cache = True
    config.text_config.pad_token_id = 0
    stock = Qwen3VLForConditionalGeneration(config).eval()
    stock.save_pretrained(tmp_path)

    input_ids = torch.full((1, 68), 7, dtype=torch.long)
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    if with_image:
        input_ids[0, 1] = config.vision_start_token_id
        input_ids[0, 2:6] = config.image_token_id
        input_ids[0, 6] = config.vision_end_token_id
        token_types = torch.zeros_like(input_ids)
        token_types[0, 2:6] = 1
        inputs.update(
            mm_token_type_ids=token_types,
            image_grid_thw=torch.tensor([[1, 4, 4]]),
            pixel_values=torch.randn(16, 24),
        )

    generation = {
        "max_new_tokens": 3,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected = stock.generate(**inputs, **generation)
    model = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    actual = model.generate(**inputs, **generation)

    torch.testing.assert_close(actual.sequences, expected.sequences)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-4)
