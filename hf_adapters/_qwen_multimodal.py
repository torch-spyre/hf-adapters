"""Image prefill and multimodal RoPE shared by the Qwen VLM adapters."""

from collections.abc import Callable, Iterable

import torch
from torch import nn
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen3_5ForConditionalGeneration,
)

from hf_adapters.hf_common import (
    PrecomputedRotaryEmbedding,
    PrefillContext,
    embed_text_tokens,
    run_lm_head,
    to_default_device_layout,
)

GENERATION_INPUT_NAMES = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
GENERATION_TOKEN_ALIGNED_INPUTS = {"mm_token_type_ids": 0}
QwenVisionModel = Qwen2_5_VLForConditionalGeneration | Qwen3_5ForConditionalGeneration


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


def logits_from_embeds(
    backbone_forward: Callable[..., torch.Tensor],
    model: QwenVisionModel,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Decode with the image prompt's rotary offset but unchanged cache indices."""
    del input_ids
    positions = position_ids.to("cpu") + model.model.rope_deltas
    hidden_states = backbone_forward(
        model,
        None,
        positions,
        attention_mask,
        key_caches,
        value_caches,
        cache_index,
        inputs_embeds=inputs_embeds,
    )
    logits: torch.Tensor = run_lm_head(model, hidden_states, logits_to_keep=1)
    return logits


def prefill_forward(
    backbone_forward: Callable[..., torch.Tensor],
    model: QwenVisionModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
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
        chunk_embeds: torch.Tensor = embed_text_tokens(model, input_ids[:, rows])
        if image_slots is not None and features is not None:
            slots = image_slots[:, rows]
            chunk_image_mask = slots >= 0
            if chunk_image_mask.any():
                chunk_features = features[slots[chunk_image_mask]].to(
                    chunk_embeds.dtype
                )
                embedded_chunk = chunk_embeds.to("cpu").masked_scatter(
                    chunk_image_mask.unsqueeze(-1), chunk_features
                )
                chunk_embeds = to_default_device_layout(embedded_chunk.to(device))
        hidden_states = backbone_forward(
            model,
            None,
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
