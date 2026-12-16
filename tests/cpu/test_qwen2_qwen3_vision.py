from pathlib import Path

import pytest
import torch
from transformers import AutoModelForImageTextToText, Qwen2VLConfig, Qwen3VLConfig

from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText


def _config(generation: int) -> Qwen2VLConfig | Qwen3VLConfig:
    text_config = {
        "vocab_size": 128,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 3,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    token_ids = {
        "image_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
    }
    if generation == 2:
        return Qwen2VLConfig(
            text_config=text_config,
            vision_config={
                "depth": 1,
                "embed_dim": 64,
                "hidden_size": 128,
                "num_heads": 2,
                "patch_size": 4,
            },
            tie_word_embeddings=True,
            **token_ids,
        )
    return Qwen3VLConfig(
        text_config=text_config,
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "out_hidden_size": 128,
            "intermediate_size": 128,
            "num_heads": 2,
            "patch_size": 4,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0, 1],
        },
        **token_ids,
    )


@pytest.mark.parametrize("generation", [2, 3])
@torch.no_grad()
def test_qwen_vlm_chunked_generation_matches_stock(
    tmp_path: Path, generation: int
) -> None:
    torch.random.default_generator.manual_seed(42)
    stock = AutoModelForImageTextToText.from_config(_config(generation)).eval()
    stock.save_pretrained(tmp_path)
    image_tokens = [5, 122] + [121] * 16 + [123] + [6] * 51
    input_ids = torch.tensor([image_tokens, [0] * 67 + [7, 8, 9]])
    image_batch = {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(0).long(),
        "pixel_values": torch.randn(64, 3 * 2 * 4 * 4),
        "image_grid_thw": torch.tensor([[1, 8, 8]]),
        "mm_token_type_ids": input_ids.eq(121).int(),
    }
    text_ids = torch.tensor([[5, 8, 12]])
    text_batch = {"input_ids": text_ids, "attention_mask": torch.ones_like(text_ids)}
    expected = [
        stock.generate(
            **batch, max_new_tokens=3, return_dict_in_generate=True, output_logits=True
        )
        for batch in (image_batch, text_batch)
    ]
    adapted = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    with torch.compiler.set_stance("force_eager"):
        for batch, reference in zip((image_batch, text_batch), expected, strict=True):
            actual = adapted.generate(
                **batch,
                max_new_tokens=3,
                return_dict_in_generate=True,
                output_logits=True,
            )
            torch.testing.assert_close(actual.sequences, reference.sequences)
            torch.testing.assert_close(
                actual.logits, reference.logits, atol=2e-5, rtol=2e-4
            )
