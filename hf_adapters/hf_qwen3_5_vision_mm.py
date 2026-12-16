"""Qwen3.5 image-to-text: stock CPU vision tower, shared Spyre hybrid decoder."""

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextRotaryEmbedding,
)

from hf_adapters import hf_qwen3_5
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
    PrefillContext,
    embed_text_tokens,
    make_cache_index,
    run_lm_head,
    to_default_device_layout,
)

_GENERATION_INPUT_NAMES = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
_GENERATION_TOKEN_ALIGNED_INPUTS = {"mm_token_type_ids": 0}


class _MultimodalRotaryEmbedding(PrecomputedRotaryEmbedding):
    """Select the temporal, height or width position for each rotary frequency."""

    def __init__(
        self, original_rope: Qwen3_5TextRotaryEmbedding, head_dim: int
    ) -> None:
        super().__init__(original_rope, padded_head_dim=head_dim)
        self._axes = torch.zeros(head_dim // 2, dtype=torch.long)
        sections = original_rope.mrope_section
        if sections is None:
            raise ValueError("Qwen3.5 vision requires mrope_section")
        for axis in (1, 2):
            self._axes[axis : 3 * sections[axis] : 3] = axis
        self._frequency_indices = torch.arange(head_dim // 2)

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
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


def prepare_for_spyre(model: Qwen3_5ForConditionalGeneration) -> None:
    hf_qwen3_5.prepare_for_spyre(model)
    setattr(model, "_spyre_cpu_submodules", ("model.visual",))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    model._spyre_rope = _MultimodalRotaryEmbedding(
        model.model.language_model.rotary_emb,
        model.model.language_model.config.head_dim,
    )


def _logits_from_embeds(
    model: Qwen3_5ForConditionalGeneration,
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
    hidden_states = hf_qwen3_5._run_backbone_forward(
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


def _prefill_forward(
    model: Qwen3_5ForConditionalGeneration,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    prefill_context: PrefillContext | None = None,
    logits_to_keep: int = 1,
) -> torch.Tensor:
    """Align image features and M-RoPE with the normalized prompt, then prefill."""
    del cache_index
    if prefill_context is None:
        raise ValueError("Qwen3.5 vision requires chunked prefill")
    input_ids = input_ids.to("cpu")
    image_grid_thw = image_grid_thw.to("cpu")
    prompt_lengths = position_ids[:, -1:].to("cpu") + 1
    padded_len = input_ids.shape[1]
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
    text_embeds = embed_text_tokens(model, input_ids)
    device = text_embeds.device
    embeds = text_embeds.to("cpu")
    image_mask, _ = model.model.get_placeholder_mask(
        input_ids, embeds, image_features=features
    )
    embeds = embeds.masked_scatter(image_mask, features.to(embeds.dtype))

    chunk_size = prefill_context.chunk_size
    for start in range(0, padded_len, chunk_size):
        end = start + chunk_size
        if start:
            attention_mask = prefill_context.build_attention_mask(start)
        chunk_cache_index = make_cache_index(start, chunk_size, device)
        chunk_embeds = to_default_device_layout(
            embeds[:, start:end].contiguous().to(device)
        )
        hidden_states = hf_qwen3_5._run_backbone_forward(
            model,
            None,
            positions[..., start:end],
            attention_mask.to(device),
            key_caches,
            value_caches,
            chunk_cache_index,
            inputs_embeds=chunk_embeds,
        )
    logits: torch.Tensor = run_lm_head(
        model, hidden_states, logits_to_keep=logits_to_keep
    )
    return logits
