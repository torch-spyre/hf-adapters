"""Qwen3.5 MoE image-to-text with a stock CPU vision tower."""

from functools import partial

from torch import nn
from transformers import Qwen3_5MoeForConditionalGeneration

from hf_adapters import _qwen_vision, hf_qwen3_5_moe, hf_qwen3_5_vision_mm

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = hf_qwen3_5_vision_mm._preserve_cpu_dtypes
SPYRE_TP_CPU_STAGED_MODULES = hf_qwen3_5_moe.SPYRE_TP_CPU_STAGED_MODULES
spyre_tp_replicated_linear_modules = hf_qwen3_5_moe.spyre_tp_replicated_linear_modules

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen3_5_moe._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds,
    backbone_forward=hf_qwen3_5_moe._run_backbone_forward,
)


def spyre_tp_cpu_replicated_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Keep the vision weights and expert routers on CPU on every rank."""
    del tp_size
    return {
        name
        for name, module in model.named_modules()
        if (name.startswith("model.visual.") or name.endswith(".mlp.gate"))
        and next(module.parameters(recurse=False), None) is not None
    }


def prepare_for_spyre(model: Qwen3_5MoeForConditionalGeneration) -> None:
    hf_qwen3_5_moe.prepare_for_spyre(model)
    hf_qwen3_5_vision_mm._prepare_vision(model)
