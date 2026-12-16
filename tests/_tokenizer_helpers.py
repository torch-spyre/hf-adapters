# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared tokenizer loading for CPU and Spyre model tests."""

import os
from types import ModuleType
from typing import Any

from transformers import PreTrainedTokenizerBase


def load_tokenizer_common(
    model_path: str | os.PathLike[str],
    *,
    adapter_module: ModuleType | None = None,
    trust_remote_code: bool | None = None,
    **kwargs: Any,
) -> PreTrainedTokenizerBase:
    """Load from the adapter layout, preserving explicit subfolders and configs."""
    from transformers import AutoConfig, AutoTokenizer

    if adapter_module is None and "subfolder" not in kwargs:
        from hf_adapters.auto_spyre_model import resolve_adapter_module

        adapter_module = resolve_adapter_module(
            model_path, trust_remote_code=trust_remote_code
        )
    subfolder: str = kwargs.get(
        "subfolder", getattr(adapter_module, "TOKENIZER_SUBFOLDER", "")
    )
    tokenizer_kwargs: dict[str, Any] = {**kwargs, "subfolder": subfolder}
    if "subfolder" not in kwargs and subfolder and "config" not in kwargs:
        tokenizer_kwargs["config"] = AutoConfig.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, **kwargs
        )
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, **tokenizer_kwargs
    )
    return tokenizer
