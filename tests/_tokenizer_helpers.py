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
    """Load a tokenizer from the adapter's repository layout.

    Explicit ``subfolder`` arguments take precedence over adapter defaults.
    Adapter tokenizer subfolders use the root model config because they may
    contain tokenizer files only, including in fresh offline Hub caches.
    """
    from transformers import AutoConfig, AutoTokenizer

    if "subfolder" not in kwargs:
        if adapter_module is None:
            from hf_adapters.auto_spyre_model import resolve_adapter_module

            adapter_module = resolve_adapter_module(
                model_path, trust_remote_code=trust_remote_code
            )
        kwargs["subfolder"] = getattr(adapter_module, "TOKENIZER_SUBFOLDER", "")
        if kwargs["subfolder"] and "config" not in kwargs:
            config_kwargs: dict[str, Any] = {
                key: kwargs[key]
                for key in (
                    "cache_dir",
                    "revision",
                    "token",
                    "local_files_only",
                    "force_download",
                    "code_revision",
                )
                if key in kwargs
            }
            kwargs["config"] = AutoConfig.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, **config_kwargs
            )
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, **kwargs
    )
    return tokenizer
