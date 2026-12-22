"""Qwen3.5 image-to-text: stock CPU vision tower, shared Spyre hybrid decoder."""

from functools import partial

from transformers import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)

from hf_adapters import _qwen_vision, hf_qwen3_5
from hf_adapters.hf_common import BLOCK_SIZE

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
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
    _prepare_vision(model)


def _prepare_vision(
    model: Qwen3_5ForConditionalGeneration | Qwen3_5MoeForConditionalGeneration,
) -> None:
    host_modules: tuple[str, ...] = tuple(getattr(model, "_spyre_cpu_submodules", ()))
    setattr(model, "_spyre_cpu_submodules", (*host_modules, "model.visual"))
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    decoder = model.model.language_model
    original = decoder.rotary_emb
    model._spyre_rope = _qwen_vision.MultimodalRotaryEmbedding(
        original, decoder.config.head_dim, original.mrope_section
    )
