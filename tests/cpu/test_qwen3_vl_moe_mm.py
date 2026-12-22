from pathlib import Path

import torch
from transformers import Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration

from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText


@torch.inference_mode()
def test_deepstack_prefill_and_decode(tmp_path: Path) -> None:
    torch.manual_seed(7)
    config = Qwen3VLMoeConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 128,
            "moe_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "max_position_embeddings": 256,
            "eos_token_id": None,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 2,
            "out_hidden_size": 128,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0, 1],
        },
        image_token_id=126,
        video_token_id=125,
        vision_start_token_id=124,
        vision_end_token_id=123,
    )
    stock = Qwen3VLMoeForConditionalGeneration(config).eval()
    stock.save_pretrained(tmp_path)
    input_ids = torch.randint(3, 100, (2, 70))
    input_ids[0, 4:10] = torch.tensor([124, 126, 126, 126, 126, 123])
    input_ids[1, :9] = 0
    inputs = {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(0).long(),
        "mm_token_type_ids": input_ids.eq(126).int(),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "pixel_values": torch.randn(16, 3 * 2 * 2 * 2),
    }
    expected = stock.generate(
        **inputs,
        max_new_tokens=3,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True,
    )
    model = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    actual = model.generate(
        **inputs,
        max_new_tokens=3,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True,
    )
    torch.testing.assert_close(actual.sequences, expected.sequences)
    for observed, reference in zip(actual.logits, expected.logits, strict=True):
        torch.testing.assert_close(observed, reference, atol=3e-5, rtol=3e-5)
