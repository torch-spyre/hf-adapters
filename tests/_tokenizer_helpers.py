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

    if "subfolder" not in kwargs:
        if adapter_module is None:
            from hf_adapters.auto_spyre_model import resolve_adapter_module

            adapter_module = resolve_adapter_module(
                model_path, trust_remote_code=trust_remote_code
            )
        subfolder: str = getattr(adapter_module, "TOKENIZER_SUBFOLDER", "")
        if subfolder:
            if "config" not in kwargs:
                kwargs["config"] = AutoConfig.from_pretrained(
                    model_path, trust_remote_code=trust_remote_code, **kwargs
                )
            kwargs["subfolder"] = subfolder
    return AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, **kwargs
    )
