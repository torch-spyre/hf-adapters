"""Prepared small VLM prefill/decode against independent stock HF outputs."""

from typing import Any

import pytest
import torch
from transformers import (
    Granite4VisionConfig,
    Granite4VisionForConditionalGeneration,
    Ministral3Config,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralVisionConfig,
)
from transformers.cache_utils import DynamicCache

pytestmark = [
    pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning"),
    # Mistral3's existing native masked_scatter stage counts selected rows using
    # this known backend fallback. All other backend fallbacks remain errors.
    pytest.mark.filterwarnings(
        "ignore:torch.ops.spyre.cumsum_cpu_fallback is falling back to cpu:torch_spyre.ops.fallbacks.FallbackWarning"
    ),
]


def _tiny_model(family: str, text_head_dim: int) -> Any:
    if family == "mistral3":
        config = Mistral3Config(
            text_config=Ministral3Config(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=128,
            ),
            vision_config=PixtralVisionConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=2,
                head_dim=64,
                patch_size=4,
                image_size=16,
            ),
            image_token_id=10,
            spatial_merge_size=2,
            vision_feature_layer=-1,
        )
        return (
            Mistral3ForConditionalGeneration(config)
            .float()
            .eval()
            .requires_grad_(False)
        )
    config = Granite4VisionConfig(
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "image_size": 8,
            "patch_size": 2,
        },
        text_config={
            "model_type": "granite4_vision_text",
            "vocab_size": 128,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 6,
            "num_attention_heads": 128 // text_head_dim,
            "num_key_value_heads": 1,
            "head_dim": text_head_dim,
        },
        qformer_config={
            "model_type": "blip_2_qformer",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
        },
        image_token_index=10,
        image_grid_pinpoints=[[8, 8]],
        vision_feature_select_strategy="full",
        downsample_rate="1/2",
        deepstack_layer_map=[[0, 0], [1, 1]],
        spatial_target_layers=[2, 3, 4, 5],
        projector_dropout=0.0,
    )
    config.image_token_id = 10
    return (
        Granite4VisionForConditionalGeneration(config)
        .float()
        .eval()
        .requires_grad_(False)
    )


@pytest.mark.parametrize(
    ("family", "text_head_dim"), [("mistral3", 128), ("granite", 128), ("granite", 64)]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_tiny_vlm(family: str, text_head_dim: int, dtype: torch.dtype) -> None:
    import torch_spyre  # noqa: F401

    from hf_adapters import hf_common, hf_granite_vision_mm, hf_mistral3_vision_mm
    from tests.spyre.test_vlm_e2e_spyre import _adapter_teacher_forced_steps

    torch.set_num_threads(2)
    torch.manual_seed(924)
    model = _tiny_model(family, text_head_dim)
    module = hf_granite_vision_mm if family == "granite" else hf_mistral3_vision_mm
    pixels = (
        torch.randn(1, 2, 3, 8, 8) if family == "granite" else torch.randn(1, 3, 16, 16)
    )
    sizes = torch.tensor([[8, 8]]) if family == "granite" else torch.tensor([[16, 16]])
    image_output = model.model.get_image_features(pixels, image_sizes=sizes)
    if family == "granite":
        count = sum(t.shape[0] for t in image_output.deepstack_features[0][1])
    else:
        count = sum(t.shape[0] for t in image_output.pooler_output)
    print("image count", family, count)
    ids = torch.ones(1, count + 3, dtype=torch.long)
    ids[:, 1 : count + 1] = 10
    attention_mask = torch.ones_like(ids)
    first = model(
        input_ids=ids,
        attention_mask=attention_mask,
        pixel_values=pixels,
        image_sizes=sizes,
        cache=DynamicCache(config=model.config.text_config),
        use_cache=True,
    )
    assert first.cache is not None
    assert first.cache.get_seq_length() == ids.shape[-1]
    token = first.logits[:, -1].argmax(-1)
    second = model(
        input_ids=token[:, None],
        attention_mask=torch.ones(1, ids.shape[-1] + 1),
        cache=first.cache,
        use_cache=True,
    )
    assert second.cache is not None
    assert second.cache.get_seq_length() == ids.shape[-1] + 1
    expected = [first.logits[0, -1].float(), second.logits[0, -1].float()]
    model.to(dtype=dtype)
    hf_common.move_model_to_spyre(model, module, dtype)
    if family == "granite":
        assert hf_common.kv_cache_shapes(model) == [(1, 128, text_head_dim)] * 6
    batch = {
        "input_ids": ids,
        "attention_mask": attention_mask,
        "pixel_values": pixels.to(dtype),
        "image_sizes": sizes,
    }
    actual = _adapter_teacher_forced_steps(
        module, model, batch, [int(token), int(second.logits[:, -1].argmax(-1))]
    )
    for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1).item()
        print(family, dtype, index, cosine)
        assert torch.isfinite(a).all()
        assert cosine >= 0.99
