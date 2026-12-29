# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared tokenizer loading for CPU and Spyre model tests."""

import os
from types import ModuleType
from typing import Any

from transformers import PreTrainedTokenizerBase

from hf_adapters._model_loading import load_tokenizer


def load_tokenizer_common(
    model_path: str | os.PathLike[str],
    *,
    adapter_module: ModuleType | None = None,
    trust_remote_code: bool | None = None,
    **kwargs: Any,
) -> PreTrainedTokenizerBase:
    """Load from the adapter layout, preserving explicit subfolders and configs."""
    tokenizer_subfolder: str = ""
    if "subfolder" not in kwargs:
        if adapter_module is None:
            from hf_adapters.auto_spyre_model import resolve_adapter_module

            adapter_module = resolve_adapter_module(
                model_path, trust_remote_code=trust_remote_code
            )
        tokenizer_subfolder = getattr(adapter_module, "TOKENIZER_SUBFOLDER", "")
    return load_tokenizer(
        model_path,
        tokenizer_subfolder=tokenizer_subfolder,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
