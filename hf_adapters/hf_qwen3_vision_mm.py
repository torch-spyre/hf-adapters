"""Qwen3-VL generation with stock CPU vision and a shared Qwen3 decoder."""

from functools import partial

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
)

from hf_adapters import _qwen_vision, hf_qwen3

_GENERATION_INPUT_NAMES = _qwen_vision.GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision.GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision.GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen3._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen3._run_backbone_forward
)


def prepare_for_spyre(model: Qwen3VLForConditionalGeneration) -> None:
    hf_qwen3.prepare_for_spyre(model)
    text_model = model.model.language_model
    rotary = text_model.rotary_emb
    _qwen_vision.configure_vision(
        model,
        _qwen_vision.make_interleaved_rope(
            rotary, text_model.config.head_dim, rotary.mrope_section
        ),
    )
