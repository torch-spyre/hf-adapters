"""Qwen4 image-to-text: stock CPU vision tower, shared Spyre hybrid MoE decoder."""

from functools import partial
from os import PathLike
from posixpath import join
from typing import Any

from torch import nn
from transformers import (
    AutoProcessor,
    PreTrainedTokenizerBase,
    Qwen2VLImageProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
    Qwen4MoeForConditionalGeneration,
)
from transformers.processing_utils import ProcessorMixin
from transformers.utils.hub import cached_file

from hf_adapters import _qwen_vision, hf_qwen4_moe
from hf_adapters._model_loading import load_tokenizer
from hf_adapters.hf_common import BLOCK_SIZE

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = hf_qwen4_moe._preserve_cpu_dtypes
SPYRE_TP_CPU_STAGED_MODULES = hf_qwen4_moe.SPYRE_TP_CPU_STAGED_MODULES
spyre_tp_replicated_linear_modules = hf_qwen4_moe.spyre_tp_replicated_linear_modules

_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=hf_qwen4_moe._run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=hf_qwen4_moe._run_backbone_forward
)


def load_processor(model_path: str | PathLike[str], **kwargs: Any) -> ProcessorMixin:
    """Load a Qwen4 vision processor without executing checkpoint code."""
    compat_subfolder = join(
        kwargs.get("subfolder", ""), hf_qwen4_moe.TOKENIZER_SUBFOLDER
    )
    lookup_options = {
        name: kwargs[name]
        for name in (
            "cache_dir",
            "force_download",
            "local_files_only",
            "revision",
            "token",
        )
        if name in kwargs
    }
    compat_tokenizer_file: str | None = cached_file(
        model_path,
        "tokenizer.json",
        subfolder=compat_subfolder,
        _raise_exceptions_for_missing_entries=False,
        **lookup_options,
    )
    if compat_tokenizer_file is None:
        processor: ProcessorMixin = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=False, **kwargs
        )
        return processor

    tokenizer: PreTrainedTokenizerBase = load_tokenizer(
        model_path,
        tokenizer_subfolder=compat_subfolder,
        trust_remote_code=False,
        **kwargs,
    )
    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor.from_pretrained(model_path, **kwargs),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor.from_pretrained(model_path, **kwargs),
        chat_template=tokenizer.chat_template,
    )


def spyre_tp_cpu_replicated_modules(model: nn.Module, tp_size: int) -> set[str]:
    return hf_qwen4_moe.spyre_tp_cpu_replicated_modules(model, tp_size) | {
        name
        for name, module in model.named_modules()
        if name.startswith("model.visual.")
        and next(module.parameters(recurse=False), None) is not None
    }


def prepare_for_spyre(model: Qwen4MoeForConditionalGeneration) -> None:
    decoder = model.model.language_model
    original = decoder.rotary_emb
    rope = _qwen_vision.MultimodalRotaryEmbedding(
        original, decoder.config.head_dim, original.mrope_section
    )
    hf_qwen4_moe.prepare_for_spyre(model, rope=rope)
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    host_modules: list[str] = getattr(model, "_spyre_cpu_submodules")
    host_modules[:] = [
        name for name in host_modules if not name.startswith("model.visual.")
    ]
    host_modules.append("model.visual")
