"""Qwen3.5 image-to-text: stock CPU vision tower, shared Spyre hybrid decoder."""

from functools import partial

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from hf_adapters import _qwen_vision, hf_qwen3_5

_GENERATION_INPUT_NAMES = _qwen_vision.GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision.GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision.GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

spyre_tp_replicated_linear_modules = hf_qwen3_5.spyre_tp_replicated_linear_modules

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen3_5._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen3_5._run_backbone_forward
)


def prepare_for_spyre(model: Qwen3_5ForConditionalGeneration) -> None:
    hf_qwen3_5.prepare_for_spyre(model)
    text_model = model.model.language_model
    rope = text_model.rotary_emb
    sections = rope.mrope_section
    if sections is None:
        raise ValueError("Qwen3.5 vision requires mrope_section")
    axes = torch.zeros(text_model.config.head_dim // 2, dtype=torch.long)
    for axis in (1, 2):
        axes[axis : 3 * sections[axis] : 3] = axis
    _qwen_vision.configure_vision(
        model, _qwen_vision.MultimodalRotaryEmbedding(rope, axes)
    )
