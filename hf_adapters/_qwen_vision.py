"""Shared image prefill, multimodal RoPE and text decode for Qwen VLMs."""

from collections.abc import Callable, Sequence

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VLForConditionalGeneration,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForConditionalGeneration,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForConditionalGeneration,
)

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
    PrefillContext,
    embed_text_tokens,
    run_lm_head,
    to_default_device_layout,
)

QwenVisionModel = (
    Qwen2VLForConditionalGeneration
    | Qwen2_5_VLForConditionalGeneration
    | Qwen3_5ForConditionalGeneration
    | Qwen3_5MoeForConditionalGeneration
    | Qwen3VLForConditionalGeneration
    | Qwen4MoeForConditionalGeneration
)
GENERATION_INPUT_NAMES = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
GENERATION_REQUIRED_INPUT_NAMES: tuple[str, ...] = ()
GENERATION_TOKEN_ALIGNED_INPUTS = {"mm_token_type_ids": 0}


class MultimodalRotaryEmbedding(PrecomputedRotaryEmbedding):
    """Select the temporal, height or width position for each rotary frequency."""

    def __init__(self, original_rope: torch.nn.Module, axes: torch.Tensor) -> None:
        super().__init__(original_rope, padded_head_dim=2 * axes.numel())
        self._axes = axes
        self._frequency_indices = torch.arange(axes.numel())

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


def make_interleaved_rope(
    original: torch.nn.Module, head_dim: int, sections: Sequence[int] | None
) -> MultimodalRotaryEmbedding:
    if sections is None:
        raise ValueError("Interleaved Qwen vision RoPE requires mrope_section")
    axes = torch.zeros(head_dim // 2, dtype=torch.long)
    for axis in (1, 2):
        axes[axis : 3 * sections[axis] : 3] = axis
    return MultimodalRotaryEmbedding(original, axes)


def configure_vision(model: QwenVisionModel, rope: MultimodalRotaryEmbedding) -> None:
    host_modules: tuple[str, ...] = tuple(
        name
        for name in getattr(model, "_spyre_cpu_submodules", ())
        if name != "model.visual" and not name.startswith("model.visual.")
    )
    setattr(model, "_spyre_cpu_submodules", (*host_modules, "model.visual"))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    setattr(model, "_spyre_prefill_chunk_size", BLOCK_SIZE)
    model._spyre_rope = rope


def logits_from_embeds(
    model: QwenVisionModel,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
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


def prefill_forward(
    model: QwenVisionModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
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
    deepstack: tuple[torch.Tensor, ...] = ()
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
        text_embeds: torch.Tensor = embed_text_tokens(model, input_ids).to("cpu")
        image_mask, _ = model.model.get_placeholder_mask(
            input_ids, text_embeds, image_features=features
        )
        embeds = text_embeds.masked_scatter(image_mask, features.to(text_embeds.dtype))
        if isinstance(model, Qwen3VLForConditionalGeneration):
            deepstack_parts: list[tuple[torch.Tensor, ...]] = (
                getattr(vision_output, "deepstack_features", None) or []
            )
            deepstack = tuple(
                torch.zeros_like(embeds).masked_scatter(
                    image_mask, torch.cat(feature_parts).to(embeds.dtype)
                )
                for feature_parts in deepstack_parts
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
            else to_default_device_layout(embeds[:, rows].contiguous().to(device))
        )
        layer_inputs: dict[str, tuple[torch.Tensor, ...]] = {}
        if deepstack:
            layer_inputs["layer_additions"] = tuple(
                to_default_device_layout(features[:, rows].contiguous().to(device))
                for features in deepstack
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
            **layer_inputs,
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
