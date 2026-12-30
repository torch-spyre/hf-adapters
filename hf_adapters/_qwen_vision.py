"""Shared image prefill and multimodal RoPE for Qwen decoders."""

from collections.abc import Callable, Iterable
from typing import TypeVar

import torch
from torch import nn
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
    Qwen4MoeForConditionalGeneration,
)

from hf_adapters.hf_common import (
    PrecomputedRotaryEmbedding,
    PrefillContext,
    embed_text_tokens,
    run_lm_head,
    to_default_device_layout,
)

_GENERATION_INPUT_NAMES = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
_GENERATION_REQUIRED_INPUT_NAMES: tuple[str, ...] = ()
_GENERATION_TOKEN_ALIGNED_INPUTS = {"mm_token_type_ids": 0}
QwenVisionModel = (
    Qwen2_5_VLForConditionalGeneration
    | Qwen2VLForConditionalGeneration
    | Qwen3_5ForConditionalGeneration
    | Qwen3_5MoeForConditionalGeneration
    | Qwen3VLForConditionalGeneration
    | Qwen3VLMoeForConditionalGeneration
    | Qwen4MoeForConditionalGeneration
)
CacheEntry = TypeVar("CacheEntry")


class MultimodalRotaryEmbedding(PrecomputedRotaryEmbedding):
    """Select the temporal, height or width position for each rotary frequency."""

    def __init__(
        self: "MultimodalRotaryEmbedding",
        original_rope: nn.Module,
        frequency_axes: torch.Tensor,
    ) -> None:
        super().__init__(original_rope, padded_head_dim=2 * frequency_axes.numel())
        self._axes = frequency_axes
        self._frequency_indices = torch.arange(frequency_axes.numel())

    def forward(
        self: "MultimodalRotaryEmbedding",
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        if position_ids.ndim == 2:
            rotations: torch.Tensor = super().forward(hidden_states, position_ids)
            return rotations

        positions = position_ids.to("cpu").permute(1, 2, 0)[..., self._axes]
        self._extend_cache(int(positions.max()) + 1)
        assert self._freq_cache is not None
        matrices = self._freq_cache.permute(0, 3, 1, 2)
        selected = matrices[positions, self._frequency_indices].permute(0, 1, 3, 4, 2)
        return selected.contiguous().to(hidden_states.device)


def interleaved_rope(
    rotary: nn.Module, head_dim: int, sections: list[int] | None
) -> MultimodalRotaryEmbedding:
    if sections is None:
        raise ValueError("Qwen interleaved vision RoPE requires mrope_section")
    frequency_axes = torch.zeros(head_dim // 2, dtype=torch.long)
    for axis in (1, 2):
        frequency_axes[axis : 3 * sections[axis] : 3] = axis
    return MultimodalRotaryEmbedding(rotary, frequency_axes)


def logits_from_embeds(
    model: QwenVisionModel,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[CacheEntry],
    value_caches: list[CacheEntry],
    cache_index: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    backbone_forward: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Decode with the image prompt's rotary offset but unchanged cache indices."""
    positions = position_ids.to("cpu") + model.model.rope_deltas
    hidden_states = backbone_forward(
        model,
        input_ids,
        positions,
        attention_mask,
        key_caches,
        value_caches,
        cache_index,
        inputs_embeds=inputs_embeds,
    )
    logits: torch.Tensor = run_lm_head(model, hidden_states, logits_to_keep=1)
    return logits


def _scatter_image_features(
    image_mask: torch.Tensor,
    text_embeds: torch.Tensor,
    image_features: torch.Tensor,
) -> torch.Tensor:
    """Use the host placeholder mask to index whole embedding rows on the text device."""
    image_rows = image_mask.flatten().nonzero(as_tuple=True)[0]
    count = image_rows.numel()
    hidden = text_embeds.shape[-1]
    if count * hidden != image_features.numel():
        raise ValueError(
            f"Image features and image tokens do not match, tokens: {count}, "
            f"features: {image_features.shape[0]}"
        )
    if count == 0:
        return text_embeds

    features = image_features.reshape(count, hidden).to(text_embeds.dtype)
    return (
        text_embeds.flatten(0, 1)
        .index_copy(
            0, image_rows.to(text_embeds.device), features.to(text_embeds.device)
        )
        .view_as(text_embeds)
    )


def prefill_forward(
    model: QwenVisionModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[CacheEntry],
    value_caches: list[CacheEntry],
    cache_index: torch.Tensor,
    *,
    backbone_forward: Callable[..., torch.Tensor],
    mm_token_type_ids: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    prefill_context: PrefillContext | None = None,
    logits_to_keep: int = 0,
) -> torch.Tensor:
    """Align image features and M-RoPE with the normalized prompt, then prefill."""
    if (pixel_values is None) != (image_grid_thw is None):
        raise ValueError("pixel_values and image_grid_thw must be provided together")
    if logits_to_keep < 0:
        raise ValueError("logits_to_keep must be nonnegative")
    padded_len = input_ids.shape[1]
    device = model.model.language_model.embed_tokens.weight.device
    image_slots: torch.Tensor | None = None
    features: torch.Tensor | None = None
    deepstack_features: list[torch.Tensor] = []
    if pixel_values is not None and image_grid_thw is not None:
        if mm_token_type_ids is None:
            raise ValueError("mm_token_type_ids is required with image inputs")
        input_ids = input_ids.to("cpu")
        image_grid_thw = image_grid_thw.to("cpu")
        prompt_lengths = position_ids[:, -1:].to("cpu") + 1
        valid_tokens = torch.arange(padded_len) >= padded_len - prompt_lengths
        positions, model.model.rope_deltas = model.model.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_token_type_ids.to("cpu"),
            image_grid_thw=image_grid_thw,
            attention_mask=valid_tokens,
        )
        vision_output = model.get_image_features(
            pixel_values.to("cpu"), image_grid_thw, return_dict=True
        )
        features = torch.cat(vision_output.pooler_output)
        feature_layers: list[torch.Tensor | tuple[torch.Tensor, ...]] | None = getattr(
            vision_output, "deepstack_features", None
        )
        deepstack_features = [
            layer if isinstance(layer, torch.Tensor) else torch.cat(layer)
            for layer in feature_layers or ()
        ]
        image_mask = input_ids == model.config.image_token_id
        num_image_tokens = int(image_mask.sum())
        if num_image_tokens != features.shape[0]:
            raise ValueError(
                f"Image features and tokens do not match: "
                f"tokens={num_image_tokens}, features={features.shape[0]}"
            )
        image_slots = (
            (image_mask.flatten().cumsum(0) - 1)
            .reshape_as(image_mask)
            .masked_fill(~image_mask, -1)
        )
    else:
        positions = position_ids
        model.model.rope_deltas = torch.zeros_like(position_ids[:, :1], device="cpu")

    first_output_row = max(0, padded_len - logits_to_keep) if logits_to_keep else 0
    output_chunks: list[torch.Tensor] = []
    chunks: Iterable[tuple[slice, torch.Tensor, torch.Tensor]] = (
        prefill_context.chunks(padded_len, attention_mask, device=device)
        if prefill_context is not None
        else ((slice(0, padded_len), attention_mask, cache_index),)
    )
    for rows, chunk_mask, chunk_index in chunks:
        chunk_ids = input_ids[:, rows]
        chunk_embeds: torch.Tensor = embed_text_tokens(model, chunk_ids)
        layer_additions: list[torch.Tensor] = []
        if image_slots is not None and features is not None:
            slots = image_slots[:, rows]
            chunk_image_mask = slots >= 0
            if chunk_image_mask.any():
                feature_indices = slots[chunk_image_mask]
                chunk_features = features[feature_indices]
                chunk_embeds = to_default_device_layout(
                    _scatter_image_features(
                        chunk_image_mask, chunk_embeds, chunk_features
                    )
                )
                for layer in deepstack_features:
                    additive = torch.zeros(
                        chunk_embeds.shape, dtype=chunk_embeds.dtype, device="cpu"
                    )
                    additive[chunk_image_mask] = layer[feature_indices].to(
                        additive.dtype
                    )
                    layer_additions.append(
                        to_default_device_layout(additive.to(device))
                    )
        image_kwargs = {"layer_additions": layer_additions} if layer_additions else {}
        hidden_states = backbone_forward(
            model,
            chunk_ids,
            positions[..., rows],
            chunk_mask.to(device),
            key_caches,
            value_caches,
            chunk_index,
            inputs_embeds=chunk_embeds,
            **image_kwargs,
        )
        if rows.stop > first_output_row:
            output_chunks.append(
                hidden_states[:, max(0, first_output_row - rows.start) :]
            )
    output = (
        output_chunks[0] if len(output_chunks) == 1 else torch.cat(output_chunks, dim=1)
    )
    logits: torch.Tensor = run_lm_head(model, output.contiguous())
    return logits
