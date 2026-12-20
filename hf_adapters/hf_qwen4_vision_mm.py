# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 MoE image-to-text: stock CPU vision tower, shared Spyre Qwen4 decoder.

The vision tower and patch merger run unchanged on CPU. Their features replace
the ``<|image_pad|>`` embeddings and the prompt runs through the Qwen4 text
adapter's chunked prefill with interleaved M-RoPE positions. PLE keeps hashing
the original token ids, as stock ``Qwen4MoeModel`` does. Decode is ordinary
Qwen4 text decode, shifted by the prompt's M-RoPE offset; that offset lives in
the request's ``Qwen4AuxiliaryCache``, so concurrent requests stay independent.

The checkpoint's root processor and tokenizer require Hub Python code. The
stock ``Qwen3VLProcessor`` (Transformers' processor for ``qwen4_moe``) is built
from the root image/video processors and the published ``tokenizer-compat``
tokenizer and chat template instead; see ``load_processor``.
"""

import os
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoTokenizer,
    AutoVideoProcessor,
    PretrainedConfig,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForConditionalGeneration,
)

from hf_adapters import _qwen_commons, hf_qwen4_moe
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrefillContext,
    embed_text_tokens,
    get_backbone,
    run_lm_head,
    text_config,
    to_default_device_layout,
)

_GENERATION_INPUT_NAMES = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
_GENERATION_REQUIRED_INPUT_NAMES: tuple[str, ...] = ()
_GENERATION_TOKEN_ALIGNED_INPUTS = {"mm_token_type_ids": 0}
# The CPU vision tower and Qwen4's CPU branches load in the requested weight
# dtype, while rotary buffers stay FP32.
_preserve_cpu_dtypes = True
TOKENIZER_SUBFOLDER = hf_qwen4_moe.TOKENIZER_SUBFOLDER
SPYRE_TP_CPU_STAGED_MODULES = hf_qwen4_moe.SPYRE_TP_CPU_STAGED_MODULES
_VISION_MODULE = "model.visual"

spyre_tp_replicated_linear_modules = hf_qwen4_moe.spyre_tp_replicated_linear_modules


def spyre_tp_cpu_replicated_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Keep the vision tower on the host, alongside the Qwen4 CPU branches."""
    names: set[str] = hf_qwen4_moe.spyre_tp_cpu_replicated_modules(model, tp_size)
    names.update(
        name
        for name, _ in model.named_modules()
        if name == _VISION_MODULE or name.startswith(f"{_VISION_MODULE}.")
    )
    return names


def load_processor(
    model_path: str | os.PathLike[str], **kwargs: Any
) -> Qwen3VLProcessor:
    """Build the stock processor without the checkpoint's Hub Python code.

    The root image and video processor configs are stock Qwen2-VL/Qwen3-VL
    processors. The tokenizer and Jinja chat template come from
    ``tokenizer-compat``. Callers that opt into ``trust_remote_code`` load the
    checkpoint's own processor (which needs ``tiktoken``) instead of this hook.
    """
    config: PretrainedConfig = AutoConfig.from_pretrained(model_path, **kwargs)
    tokenizer: Any = AutoTokenizer.from_pretrained(
        model_path, subfolder=TOKENIZER_SUBFOLDER, config=config, **kwargs
    )
    image_processor: Any = AutoImageProcessor.from_pretrained(model_path, **kwargs)
    video_processor: Any = AutoVideoProcessor.from_pretrained(model_path, **kwargs)
    chat_template: str | None = tokenizer.chat_template
    if chat_template is None:
        raise ValueError(
            f"{model_path}/{TOKENIZER_SUBFOLDER} does not provide a chat template"
        )
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=chat_template,
    )


def _auxiliary_cache(
    key_caches: list[hf_qwen4_moe.CacheEntry],
) -> hf_qwen4_moe.Qwen4AuxiliaryCache:
    auxiliary = key_caches[-1]
    if not isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache):
        raise TypeError("Qwen4 vision requires caches from the Qwen4 allocator")
    return auxiliary


def prepare_for_spyre(model: Qwen4MoeForConditionalGeneration) -> None:
    """Prepare the Qwen4 decoder for Spyre and keep the vision tower on CPU."""
    hf_qwen4_moe.prepare_for_spyre(model)
    # The text adapter stores a ``list[str]``; nn.Module attribute access would
    # type it as ``Tensor | Module``.
    cpu_submodules: list[str] = getattr(model, "_spyre_cpu_submodules")
    cpu_submodules.append(_VISION_MODULE)
    # Opt the multimodal prefill hook into the decoder's required chunking.
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    text_rope: Any = model._spyre_rope
    rope = _qwen_commons.MultimodalRotaryEmbedding(
        text_rope.original, text_config(model.config).head_dim
    )
    # Same inverse frequencies: reuse the rotation cache the text adapter just
    # prebuilt from the native FP32 frequencies instead of rebuilding it.
    rope.set_dtype(text_rope._freq_dtype)
    rope._freq_cache = text_rope._freq_cache
    rope._cached_len = text_rope._cached_len
    model._spyre_rope = rope


def _logits_from_embeds(
    model: Qwen4MoeForConditionalGeneration,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[hf_qwen4_moe.CacheEntry],
    value_caches: list[hf_qwen4_moe.CacheEntry],
    cache_index: torch.Tensor,
    *,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Decode with the image prompt's rotary offset but unchanged cache indices."""
    auxiliary = _auxiliary_cache(key_caches)
    positions: torch.Tensor = position_ids.to("cpu")
    if auxiliary.rope_deltas is not None:
        positions = positions + auxiliary.rope_deltas
    hidden_states: torch.Tensor = hf_qwen4_moe._run_backbone_forward(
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


def _prefill_forward(
    model: Qwen4MoeForConditionalGeneration,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[hf_qwen4_moe.CacheEntry],
    value_caches: list[hf_qwen4_moe.CacheEntry],
    cache_index: torch.Tensor,
    *,
    mm_token_type_ids: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    prefill_context: PrefillContext | None = None,
    logits_to_keep: int = 0,
) -> torch.Tensor:
    """Merge image features and M-RoPE with the normalized prompt, then prefill."""
    del cache_index
    if prefill_context is None:
        raise ValueError("Qwen4 vision requires chunked prefill")
    if (pixel_values is None) != (image_grid_thw is None):
        raise ValueError("pixel_values and image_grid_thw must be provided together")
    if logits_to_keep < 0:
        raise ValueError("logits_to_keep must be nonnegative")
    auxiliary = _auxiliary_cache(key_caches)
    padded_len: int = input_ids.shape[1]
    device: torch.device = get_backbone(model).embed_tokens.weight.device
    input_ids = input_ids.to("cpu")
    embeds: torch.Tensor | None = None
    positions: torch.Tensor
    if pixel_values is not None and image_grid_thw is not None:
        if mm_token_type_ids is None:
            raise ValueError("mm_token_type_ids is required with image inputs")
        image_grid_thw = image_grid_thw.to("cpu")
        # Prompts are left-padded; the last position id is the prompt length - 1.
        prompt_lengths: torch.Tensor = position_ids[:, -1:].to("cpu") + 1
        valid_tokens: torch.Tensor = (
            torch.arange(padded_len) >= padded_len - prompt_lengths
        )
        positions, auxiliary.rope_deltas = model.model.get_rope_index(
            input_ids,
            mm_token_type_ids=mm_token_type_ids.to("cpu"),
            image_grid_thw=image_grid_thw,
            attention_mask=valid_tokens,
        )
        vision_output: Any = model.get_image_features(
            pixel_values.to("cpu"), image_grid_thw, return_dict=True
        )
        features: torch.Tensor = torch.cat(vision_output.pooler_output)
        text_embeds: torch.Tensor = embed_text_tokens(model, input_ids).to("cpu")
        image_mask, _ = model.model.get_placeholder_mask(
            input_ids, text_embeds, image_features=features
        )
        embeds = text_embeds.masked_scatter(image_mask, features.to(text_embeds.dtype))
    else:
        positions = position_ids.to("cpu")
        auxiliary.rope_deltas = None

    first_output_row: int = max(0, padded_len - logits_to_keep) if logits_to_keep else 0
    output_chunks: list[torch.Tensor] = []
    for rows, chunk_mask, chunk_index in prefill_context.chunks(
        padded_len, attention_mask, device=device
    ):
        chunk_embeds: torch.Tensor | None = (
            None
            if embeds is None
            else to_default_device_layout(embeds[:, rows].contiguous().to(device))
        )
        hidden_states: torch.Tensor = hf_qwen4_moe._run_backbone_forward(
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
    output: torch.Tensor = (
        output_chunks[0] if len(output_chunks) == 1 else torch.cat(output_chunks, dim=1)
    )
    logits: torch.Tensor = run_lm_head(model, output.contiguous())
    return logits
