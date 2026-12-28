"""Image-slot zeroing through both adapters' real multimodal prefill entry points."""

from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("adapter", ["granite", "mistral3"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("image_slots", [0, 1, 4])
@torch.no_grad()
def test_native_image_mask_prefill(
    monkeypatch: pytest.MonkeyPatch,
    adapter: str,
    dtype: torch.dtype,
    image_slots: int,
) -> None:
    import torch_spyre  # noqa: F401

    from hf_adapters import hf_granite_vision_mm, hf_mistral3_vision_mm

    module: ModuleType = (
        hf_granite_vision_mm if adapter == "granite" else hf_mistral3_vision_mm
    )
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=10, image_token_index=10)
    )
    ids = torch.arange(128).reshape(2, 64) % 7
    # Different positions in each batch row catch accidental cross-row masking.
    ids[0, 2 : 2 + image_slots] = 10
    ids[1, 30 : 30 + image_slots] = 10
    embeddings = (torch.arange(2 * 64 * 128).reshape(2, 64, 128) % 17).to(dtype)
    selected = ids == 10
    # masked_fill must clear non-finite image placeholders as well as finite ones.
    embeddings[selected] = float("nan")
    expected = embeddings.masked_fill(selected.unsqueeze(-1), 0)
    device_embeddings = embeddings.to("spyre")
    features = torch.ones(2 * image_slots, 128, dtype=dtype)

    def embed(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
        return device_embeddings

    def image_features(
        model: Any, pixel_values: torch.Tensor, image_sizes: torch.Tensor
    ) -> torch.Tensor | dict[int, torch.Tensor]:
        return {0: features} if adapter == "granite" else features

    def inspect_embeddings(
        model: Any, inputs_embeds: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        assert inputs_embeds.device.type == "spyre"
        torch.testing.assert_close(inputs_embeds.cpu(), expected, rtol=0, atol=0)
        vision_mask: torch.Tensor = kwargs["vision_mask"]
        assert vision_mask.device.type == "cpu"
        torch.testing.assert_close(vision_mask.squeeze(-1), selected)
        if adapter == "granite":
            assert kwargs["deepstack"][0] is features
            # Existing deepstack addition must preserve subsequent text/vision
            # residuals; image-slot zeroing is only the initial embedding stage.
            residual = inputs_embeds + 2
            actual = module._inject_deepstack(residual, features, vision_mask)
            reference = expected + 2
            reference[selected] += 1
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
        else:
            assert kwargs["image_features"] is features
        return inputs_embeds

    monkeypatch.setattr(module, "embed_text_tokens", embed)
    monkeypatch.setattr(
        module,
        "_deepstack_features" if adapter == "granite" else "_image_features",
        image_features,
    )
    monkeypatch.setattr(module, "_logits_from_embeds", inspect_embeddings)
    module._prefill_forward(
        model=model,
        input_ids=ids,
        position_ids=torch.arange(64)[None].expand(2, -1),
        attention_mask=torch.zeros(2, 1, 64, 64, dtype=dtype),
        key_caches=[],
        value_caches=[],
        cache_index=torch.arange(64),
        pixel_values=torch.zeros(2, 3, 8, 8),
        image_sizes=torch.tensor([[8, 8], [8, 8]]),
    )
