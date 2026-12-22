"""Granite Docling v2: compile both transformer stacks for Spyre generation."""

from collections.abc import Callable

import torch
from transformers import PreTrainedModel
from transformers.models.granite_docling.modeling_granite_docling import (
    GraniteDoclingForConditionalGeneration,
    GraniteDoclingImageFeaturesOutput,
    GraniteDoclingVisionModel,
)

from hf_adapters.hf_common import (
    DEVICE,
    CompiledBlock,
    PrefillContext,
    bind_method,
    prepare_lm_head_for_spyre,
    prepare_pre_ln_encoder,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
    to_batch_outer_layout,
    to_default_device_layout,
)
from hf_adapters.hf_granite_vision_mm import _inject_deepstack

_GENERATION_REQUIRED_INPUT_NAMES = ("pixel_values", "pixel_attention_mask")
_GENERATION_INPUT_NAMES = (*_GENERATION_REQUIRED_INPUT_NAMES, "tile_fine_mask")
_GENERATION_TOKEN_ALIGNED_INPUTS: dict[str, int] = {}


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Keep stock tile routing and projection on CPU; compile attention and MLPs."""
    if not isinstance(model, GraniteDoclingForConditionalGeneration):
        raise TypeError("Expected GraniteDoclingForConditionalGeneration")

    vision: GraniteDoclingVisionModel = model.model.vision_model
    vision_blocks, _ = prepare_pre_ln_encoder(vision.encoder, vision.config)
    setattr(vision, "_spyre_compiled_blocks", vision_blocks)
    taps = frozenset(vision.config.deepstack_visual_indexes or [])

    def encode(
        self: GraniteDoclingVisionModel, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden = to_batch_outer_layout(self.embeddings(pixel_values).to(DEVICE))
        deepstack: list[torch.Tensor] = []
        blocks: list[CompiledBlock] = getattr(self, "_spyre_compiled_blocks")
        for layer_idx, block in enumerate(blocks):
            hidden = block(hidden, None)
            if layer_idx in taps:
                deepstack.append(hidden.cpu())
            if hidden.device.type == "spyre" and layer_idx + 1 < len(blocks):
                hidden = to_batch_outer_layout(hidden, copy=True)
        return self.post_layernorm(hidden.cpu()), deepstack

    bind_method(vision, "encode", encode)
    cpu_submodules: tuple[str, ...] = (
        "model.vision_model.embeddings",
        "model.vision_model.post_layernorm",
        "model.vision_model.connector",
    )
    if model.model.density_router is not None:
        cpu_submodules += ("model.density_router",)
    setattr(model, "_spyre_cpu_submodules", cpu_submodules)

    prepare_rope_and_heads(model)
    text = model.model.text_model
    logits_scaling: float = text.config.logits_scaling

    def scale_logits(logits: torch.Tensor) -> torch.Tensor:
        return logits / logits_scaling

    prepare_lm_head_for_spyre(model, logits_processor=scale_logits)
    setattr(model, "_spyre_text_blocks", prepare_standard_gqa_blocks(text.layers, True))
    setattr(model, "_spyre_compiled_norm", torch.compile(text.norm, dynamic=False))


def _logits_from_embeds(
    model: PreTrainedModel,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    *,
    deepstack: list[torch.Tensor] | None = None,
    image_mask: torch.Tensor | None = None,
    logits_to_keep: int = 0,
) -> torch.Tensor:
    rope: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_rope"
    )
    hidden = inputs_embeds
    freqs = rope(hidden, position_ids.to(DEVICE))
    attention_mask = attention_mask.to(DEVICE)
    for layer_idx, block in enumerate(getattr(model, "_spyre_text_blocks")):
        hidden, key_caches[layer_idx], value_caches[layer_idx] = block(
            hidden,
            freqs,
            attention_mask,
            key_caches[layer_idx],
            value_caches[layer_idx],
            cache_index,
        )
        if (
            deepstack is not None
            and image_mask is not None
            and layer_idx < len(deepstack)
        ):
            hidden = _inject_deepstack(hidden, deepstack[layer_idx], image_mask)
    norm: Callable[[torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_compiled_norm"
    )
    logits: torch.Tensor = run_lm_head(
        model, norm(hidden), logits_to_keep=logits_to_keep
    )
    return logits


def _prefill_forward(
    *,
    model: GraniteDoclingForConditionalGeneration,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    pixel_values: torch.Tensor,
    pixel_attention_mask: torch.Tensor,
    tile_fine_mask: torch.Tensor | None = None,
    logits_to_keep: int = 0,
    prefill_context: PrefillContext | None = None,
) -> torch.Tensor:
    """Replace image-token embeddings before scaling, then inject after each early block."""
    if prefill_context is not None:
        raise ValueError("Granite Docling does not support chunked prefill")
    if (
        tile_fine_mask is not None
        and not model.model.vision_model.config.use_fine_route
    ):
        raise ValueError("This Granite Docling checkpoint has no fine connector")

    outputs: GraniteDoclingImageFeaturesOutput = model.model.get_image_features(
        pixel_values.cpu(),
        pixel_attention_mask.cpu(),
        tile_fine_mask=tile_fine_mask,
        return_dict=True,
    )
    embedding: torch.nn.Embedding = model.model.text_model.embed_tokens
    hidden = embedding(input_ids.to(embedding.weight.device)).cpu()
    per_sample_features: tuple[torch.Tensor, ...] = outputs["pooler_output"]
    image_features = torch.cat(per_sample_features).to(hidden.dtype)
    image_mask = model.model.get_placeholder_mask(
        input_ids.cpu(), hidden, image_features
    ).unsqueeze(-1)
    hidden = hidden.masked_scatter(image_mask, image_features)
    hidden = hidden * model.model.text_model.embedding_multiplier
    per_layer_features: list[tuple[torch.Tensor, ...]] = outputs["deepstack_features"]
    deepstack = [torch.cat(features) for features in per_layer_features]
    return _logits_from_embeds(
        model,
        to_default_device_layout(hidden.to(DEVICE)),
        position_ids,
        attention_mask,
        key_caches,
        value_caches,
        cache_index,
        deepstack=deepstack,
        image_mask=image_mask,
        logits_to_keep=logits_to_keep,
    )
