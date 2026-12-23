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

"""Gemma 3 checkpoints whose layers are all ``full_attention``.

Some Gemma-3 checkpoints (``microsoft/harrier-oss-v1-270m``,
``att/OTel-LLM-8.3B-IT``) declare no ``sliding_attention`` layer. The anchored
sliding-window path looks up a sliding layer's cache during prefill, so
``prepare_for_spyre`` must fall back to plain attention for them.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import Gemma3TextConfig, Gemma3TextModel

from hf_adapters import hf_gemma3
from hf_adapters.hf_common import prefill_embed, set_rope_dtype


def _eager_compile(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    del kwargs
    return fn


def _config() -> Gemma3TextConfig:
    return Gemma3TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        sliding_window=4,
        layer_types=["full_attention", "full_attention"],
        max_position_embeddings=256,
    )


def test_full_attention_only_prefill_matches_hf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(torch, "compile", _eager_compile)
    model: Gemma3TextModel = Gemma3TextModel(_config()).eval()
    ids: torch.Tensor = torch.randint(3, 128, (1, 9))
    mask: torch.Tensor = torch.ones_like(ids)
    with torch.inference_mode():
        expected: torch.Tensor = model(ids, attention_mask=mask).last_hidden_state
        hf_gemma3.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        # The embedding backend's prefill driver: a multi-token prefill, the
        # path that raised ``'sliding_attention' is not in list``.
        actual: torch.Tensor = prefill_embed(
            hf_gemma3._run_backbone_forward, model, ids, mask
        )
    assert model._spyre_swa_mode is None
    # Block padding and matmul RoPE change FP32 reduction rounding.
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)
