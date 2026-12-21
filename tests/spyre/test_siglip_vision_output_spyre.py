"""Check the prepared SigLIP vision tower's post-LayerNorm output on Spyre."""

import pytest
import torch
from transformers import SiglipVisionConfig, SiglipVisionModel

from hf_adapters import hf_siglip_vision
from hf_adapters.hf_common import move_model_to_spyre

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("batch", (1, 2))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@torch.no_grad()
def test_siglip_vision_final_norm(batch: int, dtype: torch.dtype) -> None:
    torch.manual_seed(741)
    tower = (
        SiglipVisionModel(
            SiglipVisionConfig(
                hidden_size=1152,
                intermediate_size=1024,
                num_hidden_layers=2,
                num_attention_heads=16,
                image_size=384,
                patch_size=16,
            )
        )
        .eval()
        .requires_grad_(False)
        .to(dtype=dtype)
    )
    pixels = torch.randn(batch, 3, 384, 384, dtype=dtype)
    reference = tower(pixels, output_hidden_states=True)
    move_model_to_spyre(tower, hf_siglip_vision, dtype)
    actual, hidden_states = hf_siglip_vision.prefill_vision_tower(
        tower, pixels, output_hidden_states=True
    )
    assert actual.device.type == "spyre"
    assert len(hidden_states) == len(reference.hidden_states)
    torch.testing.assert_close(
        actual.cpu().float(), reference.last_hidden_state.float(), atol=0.08, rtol=0.04
    )
    for hidden, expected in zip(hidden_states, reference.hidden_states, strict=True):
        torch.testing.assert_close(
            hidden.cpu().float(), expected.float(), atol=0.08, rtol=0.04
        )
