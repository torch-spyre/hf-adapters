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

"""Compile the selected-expert decode loop and check its Spyre numerics."""

import pytest
import torch
import torch_spyre  # noqa: F401
from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

from hf_adapters import hf_olmoe
from hf_adapters.hf_common import DEVICE, moe_decode_selected_experts
from tests._moe_decode_helpers import decode_inputs, decode_reference


@pytest.mark.parametrize("tile", [32, 2], ids=["small", "multitile"])
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("scaled", [False, True])
def test_moe_decode_spyre(tile, activation, scaled):
    torch._dynamo.reset()
    tokens = 1
    x, weights, indices, gate, up, down, scale = decode_inputs(
        tokens, scaled, dtype=torch.float16
    )
    probabilities = torch.zeros(tokens, gate.shape[0], dtype=x.dtype)
    probabilities.scatter_(1, indices, weights)
    x, probabilities = x.to(DEVICE), probabilities.to(DEVICE)
    gate, up, down = (
        dma_moe_expert_weight_to_spyre(weight, device=DEVICE)
        for weight in (gate, up, down)
    )
    if scale is not None:
        scale = scale.to(DEVICE)
    weights, indices = torch.topk(probabilities.cpu(), 8, dim=-1)
    args = (x, weights, indices, gate, up, down, scale)
    # Account for dl16 rounding at the device transfer boundary.
    reference_args = tuple(arg.cpu() if arg is not None else None for arg in args)
    expected = decode_reference(*reference_args, activation)

    def decode(x, probabilities, gate, up, down, scale):
        # Keep routing in the compiled region, as in the model adapters.
        weights, indices = torch.topk(probabilities, 8, dim=-1)
        return moe_decode_selected_experts(
            x,
            weights,
            indices,
            gate,
            up,
            down,
            top_k=8,
            tile=tile,
            stick_size=64,
            activation=activation,
            per_expert_scale=scale,
        )

    compiled = torch.compile(decode, fullgraph=True, dynamic=False)
    with torch.no_grad():
        actual = compiled(x, probabilities, gate, up, down, scale).cpu()
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.01)


@pytest.mark.parametrize("tokens", [2, 4])
def test_olmoe_decode_batch_spyre(tokens):
    torch._dynamo.reset()
    x, _, _, gate, up, down, _ = decode_inputs(tokens, False, dtype=torch.float16)
    generator = torch.Generator().manual_seed(7)
    router = (torch.randn(gate.shape[0], x.shape[1], generator=generator) * 0.2).half()
    probabilities = torch.softmax(x.float() @ router.float().T, dim=-1)
    weights, indices = torch.topk(probabilities, 9, dim=-1)
    # Keep the top-8 choice unambiguous under device rounding.
    assert (weights[:, 7] - weights[:, 8]).min() > 1e-3
    expected = decode_reference(
        x, weights[:, :8], indices[:, :8], gate, up, down, None, "silu"
    )

    gate, up, down = (
        dma_moe_expert_weight_to_spyre(weight, device=DEVICE)
        for weight in (gate, up, down)
    )
    compiled = torch.compile(hf_olmoe._moe_decode, fullgraph=True, dynamic=False)
    with torch.no_grad():
        actual = compiled(
            x.to(DEVICE),
            router.to(DEVICE),
            gate,
            up,
            down,
            top_k=8,
            norm_topk_prob=False,
            tile=32,
            stick_size=64,
        ).cpu()
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.01)
