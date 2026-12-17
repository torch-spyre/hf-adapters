"""Offline coverage for Qwen2.5-VL image and text-only generation."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLTextConfig,
    Qwen2_5_VLVisionConfig,
)

from hf_adapters import hf_qwen2_5_vl
from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText
from hf_adapters.hf_common import BLOCK_SIZE


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _config(*, sliding: bool = False) -> Qwen2_5_VLConfig:
    return Qwen2_5_VLConfig(
        text_config=Qwen2_5_VLTextConfig(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            rope_parameters={"rope_type": "default", "mrope_section": [16, 24, 24]},
            use_sliding_window=sliding,
            layer_types=["sliding_attention", "full_attention"] if sliding else None,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
        ),
        vision_config=Qwen2_5_VLVisionConfig(
            depth=2,
            hidden_size=64,
            out_hidden_size=256,
            intermediate_size=128,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            window_size=8,
            fullatt_block_indexes=[1],
        ),
        image_token_id=126,
        video_token_id=125,
        vision_start_token_id=124,
        vision_end_token_id=123,
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_image_then_text_generation_matches_stock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chunked: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.manual_seed(42)
    model = Qwen2_5_VLForConditionalGeneration(_config()).eval()
    model.save_pretrained(tmp_path)
    image_ids = torch.tensor([[0, 124, 126, 126, 126, 126, 123, 5, 6]])
    if chunked:
        filler = image_ids.new_full((1, BLOCK_SIZE), 7)
        image_ids = torch.cat(
            (
                torch.cat((image_ids[:, :1], filler, image_ids[:, 1:]), dim=1),
                torch.cat((image_ids, filler), dim=1),
            )
        )
    image_count = image_ids.shape[0]
    text_ids = torch.tensor([[0, 12, 13, 14]])
    image_inputs = {
        "input_ids": image_ids,
        "attention_mask": image_ids.ne(0).long(),
        "mm_token_type_ids": image_ids.eq(126).int(),
        "image_grid_thw": torch.tensor([[1, 4, 4]]).repeat(image_count, 1),
        "pixel_values": torch.randn(16 * image_count, 3 * 2 * 2 * 2),
    }
    text_inputs = {"input_ids": text_ids, "attention_mask": text_ids.ne(0).long()}
    options: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "output_logits": True,
        "return_dict_in_generate": True,
    }
    embedding_lengths: list[int] = []

    def record_embedding_length(
        module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> None:
        embedding_lengths.append(args[0].shape[1])

    with torch.inference_mode():
        expected = [
            model.generate(**inputs, **options)
            for inputs in (image_inputs, text_inputs)
        ]
        adapted = AutoSpyreModelForImageTextToText.from_pretrained(
            tmp_path, dtype=torch.float32
        )
        adapted.model.language_model.embed_tokens.register_forward_pre_hook(
            record_embedding_length
        )
        for inputs, reference in zip(
            (image_inputs, text_inputs), expected, strict=True
        ):
            generated = adapted.generate(**inputs, **options)
            torch.testing.assert_close(generated.sequences, reference.sequences)
            assert len(generated.logits) == len(reference.logits) == 3
            for actual, target in zip(generated.logits, reference.logits, strict=True):
                torch.testing.assert_close(actual, target, atol=5e-5, rtol=5e-5)
    if chunked:
        assert max(embedding_lengths) == BLOCK_SIZE


def test_rejects_sliding_window_decoder() -> None:
    model = Qwen2_5_VLForConditionalGeneration(_config(sliding=True)).eval()
    with pytest.raises(ValueError, match="requires full-attention decoder layers"):
        hf_qwen2_5_vl.prepare_for_spyre(model)
