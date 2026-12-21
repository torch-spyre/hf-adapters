# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Target vocab matrices for the XPress drafter tests.

By default they come from the drafter's registered ``target`` in the HF cache.
``XPRESS_TARGET_EMBED`` / ``XPRESS_TARGET_LM_HEAD`` replace them with
single-tensor safetensors files, per drafter checkpoint, because each drafter
has its own target::

    XPRESS_TARGET_EMBED="<drafter>=<file>[,<drafter>=<file>...]"

Drafters that are not listed keep the default.
"""

import os
from types import ModuleType

import torch
from safetensors.torch import load_file

from tests.model_registry import CAUSAL_LM_MODELS

EMBED_ENV = "XPRESS_TARGET_EMBED"
LM_HEAD_ENV = "XPRESS_TARGET_LM_HEAD"


def _overrides(env: str, ckpt: str) -> dict[str, str]:
    """Parse ``env`` into ``{drafter checkpoint: safetensors file}``."""
    known = {
        i["path"] for i in CAUSAL_LM_MODELS.values() if i.get("kind") == "xpress_draft"
    } | {ckpt}
    files: dict[str, str] = {}
    for entry in filter(None, map(str.strip, os.environ.get(env, "").split(","))):
        drafter, sep, file = (part.strip() for part in entry.partition("="))
        if not (drafter and sep and file):
            raise ValueError(f"{env}: expected '<drafter>=<file>', got {entry!r}")
        if drafter not in known:
            raise ValueError(
                f"{env}: unknown drafter {drafter!r}, expected one of {sorted(known)}"
            )
        if drafter in files:
            raise ValueError(f"{env}: {drafter!r} is listed twice")
        files[drafter] = file
    return files


def _single_tensor(path: str) -> torch.Tensor:
    (tensor,) = load_file(path).values()
    return tensor


def target_vocab(
    module: ModuleType, ckpt: str
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The target's embedding and its own lm_head (``None`` if tied)."""
    embed_file = _overrides(EMBED_ENV, ckpt).get(ckpt)
    head_file = _overrides(LM_HEAD_ENV, ckpt).get(ckpt)
    if embed_file:
        return _single_tensor(embed_file), (
            _single_tensor(head_file) if head_file else None
        )
    if head_file:
        raise ValueError(f"{LM_HEAD_ENV} is set for {ckpt!r} but {EMBED_ENV} is not")
    target = next(i["target"] for i in CAUSAL_LM_MODELS.values() if i["path"] == ckpt)
    return module.load_target_embedding(target), module.load_target_lm_head(target)
