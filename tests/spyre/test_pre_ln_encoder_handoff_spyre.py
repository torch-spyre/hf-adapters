"""Check CLIP and SigLIP handoffs between separate compiled encoder blocks."""

import pytest
import torch
from transformers import CLIPConfig, CLIPModel, SiglipConfig, SiglipModel

from hf_adapters import hf_clip, hf_siglip
from hf_adapters.hf_common import move_model_to_spyre

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("family", ("clip", "siglip"))
@pytest.mark.parametrize(
    "dtype,batch", ((torch.float16, 1), (torch.bfloat16, 1), (torch.float16, 2))
)
@torch.inference_mode()
def test_encoder_handoff(family: str, dtype: torch.dtype, batch: int) -> None:
    torch.random.default_generator.manual_seed(264)
    shared = dict(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_hidden_layers=3,
    )
    text_config = dict(
        **shared,
        vocab_size=128,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision_config = dict(**shared, image_size=64, patch_size=16)
    model: CLIPModel | SiglipModel
    if family == "clip":
        model = CLIPModel(
            CLIPConfig(
                text_config=text_config, vision_config=vision_config, projection_dim=128
            )
        )
        adapter = hf_clip
    else:
        model = SiglipModel(
            SiglipConfig(text_config=text_config, vision_config=vision_config)
        )
        adapter = hf_siglip
    model.eval().to(dtype)
    ids = torch.randint(3, 128, (batch, 13))
    ids[:, -1] = 2
    mask = torch.ones_like(ids)
    pixels = torch.rand((batch, 3, 64, 64), dtype=dtype) - 0.5
    expected = model(input_ids=ids, attention_mask=mask, pixel_values=pixels)
    move_model_to_spyre(model, adapter, dtype)
    actual = model(input_ids=ids, attention_mask=mask, pixel_values=pixels)
    for result, reference in (
        (actual.text_embeds, expected.text_embeds),
        (actual.image_embeds, expected.image_embeds),
    ):
        cosine = torch.nn.functional.cosine_similarity(
            result.cpu().float(), reference.float()
        )
        print(f"{family=} {batch=} {dtype=} {cosine.min().item()=:.6f}")
        assert (cosine > 0.99).all().item()
    torch.testing.assert_close(
        actual.logits_per_image.cpu().float(),
        expected.logits_per_image.float(),
        rtol=0.03,
        atol=0.02,
    )
