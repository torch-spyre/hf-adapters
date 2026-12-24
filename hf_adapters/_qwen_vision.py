"""Shared image prefill and multimodal RoPE for Qwen hybrid decoders."""

from collections.abc import Callable
from typing import TypeVar

import torch
from torch import nn
from transformers import (
    Qwen3_5ForConditionalGeneration,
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
QwenVisionModel = Qwen3_5ForConditionalGeneration | Qwen4MoeForConditionalGeneration
CacheEntry = TypeVar("CacheEntry")


class MultimodalRotaryEmbedding(PrecomputedRotaryEmbedding):
    """Select the temporal, height or width position for each rotary frequency."""

    def __init__(
        self: "MultimodalRotaryEmbedding",
        original_rope: nn.Module,
        head_dim: int,
        sections: list[int] | None,
    ) -> None:
        super().__init__(original_rope, padded_head_dim=head_dim)
        self._axes = torch.zeros(head_dim // 2, dtype=torch.long)
        if sections is None:
            raise ValueError("Qwen vision requires mrope_section")
        for axis in (1, 2):
            self._axes[axis : 3 * sections[axis] : 3] = axis
        self._frequency_indices = torch.arange(head_dim // 2)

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
    input_ids: torch.Tensor,
    text_embeds: torch.Tensor,
    image_features: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Use host token IDs to index whole embedding rows on the text device."""
    image_rows = (input_ids.flatten() == image_token_id).nonzero(as_tuple=True)[0]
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
    del cache_index
    if prefill_context is None:
        raise ValueError("Qwen vision requires chunked prefill")
    if (pixel_values is None) != (image_grid_thw is None):
        raise ValueError("pixel_values and image_grid_thw must be provided together")
    if logits_to_keep < 0:
        raise ValueError("logits_to_keep must be nonnegative")
    padded_len = input_ids.shape[1]
    device = model.model.language_model.embed_tokens.weight.device
    embeds: torch.Tensor | None = None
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
        text_embeds: torch.Tensor = embed_text_tokens(model, input_ids)
        embeds = _scatter_image_features(
            input_ids, text_embeds, features, model.config.image_token_id
        )
    else:
        positions = position_ids
        model.model.rope_deltas = torch.zeros_like(position_ids[:, :1], device="cpu")

    first_output_row = max(0, padded_len - logits_to_keep) if logits_to_keep else 0
    output_chunks: list[torch.Tensor] = []
    for rows, chunk_mask, chunk_index in prefill_context.chunks(
        padded_len, attention_mask, device=device
    ):
        chunk_embeds: torch.Tensor = (
            embed_text_tokens(model, input_ids[:, rows])
            if embeds is None
            else to_default_device_layout(embeds[:, rows].contiguous())
        )
        hidden_states = backbone_forward(
            model,
            input_ids[:, rows],
            positions[..., rows],
            chunk_mask.to(device),
            key_caches,
            value_caches,
            chunk_index,
            inputs_embeds=chunk_embeds,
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
