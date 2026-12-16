"""Qwen2 and Qwen2.5-VL image-to-text with the shared Spyre GQA decoder."""

from functools import partial

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLRotaryEmbedding,
)
from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLTextConfig
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLRotaryEmbedding,
)

from hf_adapters import _qwen_vision, hf_qwen2
from hf_adapters.hf_common import rope_padded_head_dim

_GENERATION_INPUT_NAMES = _qwen_vision.GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision.GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision.GENERATION_TOKEN_ALIGNED_INPUTS
_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen2._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen2._run_backbone_forward
)


def _make_multimodal_rope(
    rope: Qwen2VLRotaryEmbedding | Qwen2_5_VLRotaryEmbedding,
    padded_head_dim: int | None,
) -> _qwen_vision.MultimodalRotaryEmbedding:
    sections = rope.mrope_section
    axes = torch.repeat_interleave(torch.arange(3), torch.tensor(sections))
    if padded_head_dim is not None:
        axes = torch.nn.functional.pad(axes, (0, padded_head_dim // 2 - axes.numel()))
    return _qwen_vision.MultimodalRotaryEmbedding(rope, axes)


def prepare_for_spyre(
    model: Qwen2VLForConditionalGeneration | Qwen2_5_VLForConditionalGeneration,
) -> None:
    config = model.config.get_text_config()
    if not isinstance(config, (Qwen2VLTextConfig, Qwen2_5_VLTextConfig)):
        raise TypeError("Qwen2/2.5-VL requires a Qwen2/2.5-VL text configuration")
    if "sliding_attention" in (config.layer_types or ()):
        raise ValueError("Qwen2/2.5-VL on Spyre requires full decoder attention")
    hf_qwen2.prepare_for_spyre(model)
    rope = _make_multimodal_rope(
        model.model.language_model.rotary_emb, rope_padded_head_dim(config)
    )
    _qwen_vision.configure_vision(model, rope)
