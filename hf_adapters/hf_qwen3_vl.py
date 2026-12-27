"""Qwen3-VL image-to-text with stock CPU vision and Spyre Qwen3 GQA."""

from functools import partial

from transformers import Qwen3VLForConditionalGeneration

from hf_adapters import _qwen_vision, hf_qwen3
from hf_adapters.hf_common import BLOCK_SIZE

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen3._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen3._run_backbone_forward
)


def prepare_for_spyre(model: Qwen3VLForConditionalGeneration) -> None:
    decoder = model.model.language_model
    rope = _qwen_vision.interleaved_rope(
        decoder.rotary_emb, decoder.config.head_dim, decoder.rotary_emb.mrope_section
    )
    hf_qwen3.prepare_for_spyre(model)
    setattr(model, "_spyre_rope", rope)
    setattr(model, "_spyre_cpu_submodules", ("model.visual",))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
