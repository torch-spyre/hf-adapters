# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Vision patch embeddings match stock HF using live weights on Spyre."""

import pytest
import torch
import torch_spyre  # noqa: F401
from transformers import (
    PixtralVisionConfig,
    PixtralVisionModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)

from hf_adapters import hf_pixtral_vision, hf_siglip_vision

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


def _assert_device_parity(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.device.type == "spyre"
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    values: torch.Tensor = actual.cpu().float()
    reference: torch.Tensor = expected.float()
    assert torch.isfinite(values).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        values.flatten(), reference.flatten(), dim=0
    )
    assert cosine > 0.999, cosine.item()
    torch.testing.assert_close(values, reference, rtol=0.04, atol=0.04)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("input_device", ("cpu", "spyre"))
def test_siglip_patch_embedding_uses_live_device_weights(
    dtype: torch.dtype, compiled: bool, input_device: str
) -> None:
    torch.manual_seed(915)
    tower = (
        SiglipVisionModel(
            SiglipVisionConfig(
                hidden_size=1152,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=16,
                image_size=384,
                patch_size=16,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    inner: SiglipVisionModel = hf_siglip_vision._get_inner(tower)
    patch_embed = hf_siglip_vision._make_patch_embed(inner)
    # Preparation precedes dtype/device movement in the production loader.
    tower.to(dtype=dtype)
    # Replacing Parameters catches closures retaining stale tensors, even on CPU.
    inner.embeddings.patch_embedding.bias = torch.nn.Parameter(
        torch.full_like(inner.embeddings.patch_embedding.bias, 0.125),
        requires_grad=False,
    )
    inner.embeddings.position_embedding.weight = torch.nn.Parameter(
        torch.randn_like(inner.embeddings.position_embedding.weight) * 0.125,
        requires_grad=False,
    )
    pixels: torch.Tensor = torch.randn(2, 3, 384, 384, dtype=dtype)
    with torch.no_grad():
        expected: torch.Tensor = inner.embeddings(pixels)
        tower.to("spyre")
        execute = (
            torch.compile(patch_embed, dynamic=False, fullgraph=True)
            if compiled
            else patch_embed
        )
        actual: torch.Tensor = execute(pixels.to(input_device))
    _assert_device_parity(actual, expected)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("input_device", ("cpu", "spyre"))
@pytest.mark.parametrize("image_size", ((64, 64), (48, 32)))
def test_pixtral_patch_embedding_preserves_cropping_and_pre_norm(
    dtype: torch.dtype,
    compiled: bool,
    input_device: str,
    image_size: tuple[int, int],
) -> None:
    torch.manual_seed(916)
    tower = (
        PixtralVisionModel(
            PixtralVisionConfig(
                hidden_size=1024,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=16,
                image_size=64,
                patch_size=16,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    patch_embed = hf_pixtral_vision._make_patch_embed_fn(tower)
    tower.to(dtype=dtype)
    tower.ln_pre.weight = torch.nn.Parameter(
        torch.linspace(0.5, 1.5, 1024, dtype=dtype), requires_grad=False
    )
    pixels: torch.Tensor = torch.randn(1, 3, 64, 64, dtype=dtype)
    with torch.no_grad():
        # Stock HF's first hidden state is the cropped, normalized patch sequence.
        expected: torch.Tensor = tower(
            pixels, image_sizes=[image_size], output_hidden_states=True
        ).hidden_states[0]
        tower.to("spyre")
        execute = (
            torch.compile(patch_embed, dynamic=False, fullgraph=True)
            if compiled
            else patch_embed
        )
        actual: torch.Tensor = execute(pixels.to(input_device), image_size)
    _assert_device_parity(actual, expected)


@pytest.mark.parametrize("architecture", ("siglip", "pixtral"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_native_patch_embedding_feeds_prepared_tower(
    architecture: str, dtype: torch.dtype
) -> None:
    torch.manual_seed(917)
    if architecture == "siglip":
        siglip = (
            SiglipVisionModel(
                SiglipVisionConfig(
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    image_size=128,
                    patch_size=16,
                )
            )
            .eval()
            .requires_grad_(False)
            .to(dtype=dtype)
        )
        pixels: torch.Tensor = torch.randn(2, 3, 128, 128, dtype=dtype)
        with torch.no_grad():
            expected: torch.Tensor = siglip(pixels).last_hidden_state
            hf_siglip_vision.prepare_for_spyre(siglip)
            # One combined move, as the production loader does: torch-spyre then
            # casts every buffer (integer position_ids included) to ``dtype``.
            siglip.to(device="spyre", dtype=dtype)
            actual: torch.Tensor = hf_siglip_vision.prefill_vision_tower(siglip, pixels)
    else:
        pixtral = (
            PixtralVisionModel(
                PixtralVisionConfig(
                    hidden_size=256,
                    intermediate_size=512,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    image_size=128,
                    patch_size=16,
                )
            )
            .eval()
            .requires_grad_(False)
            .to(dtype=dtype)
        )
        pixels = torch.randn(2, 3, 128, 128, dtype=dtype)
        image_sizes: list[tuple[int, int]] = [(96, 128), (128, 80)]
        with torch.no_grad():
            expected = pixtral(pixels, image_sizes=image_sizes).last_hidden_state
            hf_pixtral_vision.prepare_for_spyre(pixtral)
            pixtral.to(device="spyre", dtype=dtype)
            result = hf_pixtral_vision.prefill_vision_tower(
                pixtral, pixels, image_sizes
            )
            assert isinstance(result, torch.Tensor)
            actual = result
    _assert_device_parity(actual, expected)
