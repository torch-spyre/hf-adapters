"""Qwen3.5 image-to-text: stock CPU vision tower, shared Spyre hybrid decoder."""

from functools import partial

import torch
from transformers import Qwen3_5ForConditionalGeneration

from hf_adapters import _qwen_multimodal, hf_qwen3_5
from hf_adapters.hf_common import BLOCK_SIZE

_GENERATION_INPUT_NAMES = _qwen_multimodal.GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES: tuple[str, ...] = ()
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_multimodal.GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

spyre_tp_replicated_linear_modules = hf_qwen3_5.spyre_tp_replicated_linear_modules
_prefill_forward = partial(
    _qwen_multimodal.prefill_forward, hf_qwen3_5._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_multimodal.logits_from_embeds, hf_qwen3_5._run_backbone_forward
)


def prepare_for_spyre(model: Qwen3_5ForConditionalGeneration) -> None:
    hf_qwen3_5.prepare_for_spyre(model)
    setattr(model, "_spyre_cpu_submodules", ("model.visual",))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    decoder = model.model.language_model
    sections = decoder.rotary_emb.mrope_section
    if sections is None:
        raise ValueError("Qwen3.5 vision requires mrope_section")
    frequency_axes = torch.zeros(decoder.config.head_dim // 2, dtype=torch.long)
    for axis in (1, 2):
        frequency_axes[axis : 3 * sections[axis] : 3] = axis
    model._spyre_rope = _qwen_multimodal.MultimodalRotaryEmbedding(
        decoder.rotary_emb, frequency_axes
    )
