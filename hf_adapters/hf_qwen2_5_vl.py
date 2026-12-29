"""Qwen2-VL and Qwen2.5-VL: stock CPU vision towers and Spyre Qwen2 GQA."""

from functools import partial

import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)

from hf_adapters import _qwen_vision, hf_qwen2
from hf_adapters.hf_common import BLOCK_SIZE

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen2._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen2._run_backbone_forward
)


def prepare_for_spyre(
    model: Qwen2VLForConditionalGeneration | Qwen2_5_VLForConditionalGeneration,
) -> None:
    decoder = model.model.language_model
    if any(layer_type != "full_attention" for layer_type in decoder.config.layer_types):
        raise ValueError(
            "Qwen2-VL and Qwen2.5-VL on Spyre require full-attention decoder layers"
        )

    hf_qwen2.prepare_for_spyre(model)
    setattr(model, "_spyre_cpu_submodules", ("model.visual",))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    rotary = decoder.rotary_emb
    sections = torch.tensor(rotary.mrope_section, dtype=torch.long)
    frequency_axes = torch.repeat_interleave(torch.arange(3), sections)
    padded_head_dim: int = decoder.layers[0].self_attn.head_dim
    frequency_axes = torch.nn.functional.pad(
        frequency_axes, (0, padded_head_dim // 2 - frequency_axes.numel())
    )
    setattr(
        model,
        "_spyre_rope",
        _qwen_vision.MultimodalRotaryEmbedding(rotary, frequency_axes),
    )
