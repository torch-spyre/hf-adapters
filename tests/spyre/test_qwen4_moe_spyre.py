# Copyright 2026 The Torch-Spyre Authors.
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

"""Compile a small, complete Qwen4 decoder on Spyre against stock CPU logits."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.qwen4_moe")
pytest.importorskip("torch_spyre")
from transformers import Qwen4MoeForCausalLM

from hf_adapters import hf_qwen4_moe
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    allocate_kv_caches,
    make_cache_index,
    move_model_to_spyre,
)
from tests.cpu.test_qwen4_moe import _config, _mask


@torch.no_grad()
def test_qwen4_hybrid_prefill_decode_spyre() -> None:
    torch.manual_seed(794)
    reference = Qwen4MoeForCausalLM(_config()).eval().to(torch.bfloat16)
    model = Qwen4MoeForCausalLM(reference.config).eval().to(torch.bfloat16)
    model.load_state_dict(reference.state_dict())
    model.requires_grad_(False)
    length = 2 * BLOCK_SIZE + 3
    ids = torch.randint(2, reference.config.vocab_size, (1, length))
    validity = torch.ones_like(ids)
    validity[:, :7] = 0
    positions = (validity.cumsum(-1) - 1).clamp_min(0)
    expected = reference(
        input_ids=ids, attention_mask=validity, position_ids=positions, use_cache=False
    ).logits.float()
    move_model_to_spyre(model, hf_qwen4_moe, torch.bfloat16)
    keys, values = allocate_kv_caches(
        model, 1, 3 * BLOCK_SIZE, torch.bfloat16, device="spyre"
    )
    pieces = [(0, BLOCK_SIZE), (BLOCK_SIZE, BLOCK_SIZE)]
    pieces += [(2 * BLOCK_SIZE + step, 1) for step in range(3)]
    for start, size in pieces:
        output = (
            hf_qwen4_moe._run_forward(
                model,
                ids[:, start : start + size].to("spyre"),
                positions[:, start : start + size].to("spyre"),
                F.pad(
                    _mask(validity, start, size),
                    (0, 3 * BLOCK_SIZE - length),
                    value=-torch.inf,
                ).to("spyre", torch.bfloat16),
                keys,
                values,
                make_cache_index(start, size, "spyre"),
            )
            .to("cpu")
            .float()
        )
        assert torch.isfinite(output).all()
        cosine = (
            F.cosine_similarity(output[:, -1], expected[:, start + size - 1], dim=-1)
            .min()
            .item()
        )
        print(f"Qwen4 start={start} length={size} logit cosine={cosine:.6f}")
        assert cosine >= 0.99
