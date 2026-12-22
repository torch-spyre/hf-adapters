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

"""Check RFC routing and accumulation under the explicitly assumed op contract."""

import pytest
import torch

from hf_adapters.sparse_moe import (
    pack_prefill_routes,
    sparse_decode,
    sparse_decode_chunk_count,
    sparse_decode_chunked,
    sparse_prefill,
)
from tests._sparse_moe_reference import (
    dense_reference,
    reference_for_each_tile,
    register_assumed_ops,
)


@pytest.fixture(autouse=True)
def assumed_backend(monkeypatch):
    import torch_spyre._inductor.wsr as wsr

    register_assumed_ops()
    monkeypatch.setattr(wsr, "for_each_tile", reference_for_each_tile)


def inputs(tokens=35):
    generator = torch.Generator().manual_seed(48)
    x = torch.randn(tokens, 16, generator=generator) * 0.1
    gate = torch.randn(4, 16, 32, generator=generator) * 0.1
    up = torch.randn(gate.shape, generator=generator) * 0.1
    down = torch.randn(4, 32, 16, generator=generator) * 0.1
    score = torch.zeros(tokens, 4)
    score[:, 0] = 0.75
    score[:, 1] = 0.25
    score[::3, 1] = 0
    score[::3, 2] = 0.25
    return x, score, gate, up, down


def test_packed_lists():
    _, score, *_ = inputs(16)
    ids, weights, counts = pack_prefill_routes(
        score, torch.arange(16, dtype=torch.int32), 8, top_k=2
    )
    assert counts[:, 0, 0].tolist() == [2, 2, 1, 1]
    assert ids.shape == (4, 16, 32)
    assert weights.shape == (32, 4, 64)
    torch.testing.assert_close(weights[:16, :, 0], score)
    assert (weights[16:] == 0).all()
    for expert in range(4):
        selected = torch.where(score[:, expert] != 0)[0]
        torch.testing.assert_close(ids[expert, : len(selected), 0].long(), selected)
        assert (ids[expert, len(selected) :] == 16).all()


def test_packed_addresses_keep_fp32_precision():
    tokens, experts, top_k = 512, 128, 8
    selected = (torch.arange(tokens)[:, None] + torch.arange(top_k)) % experts
    score = torch.zeros(tokens, experts).scatter(1, selected, 1.0 / top_k)
    token_ids = torch.arange(tokens, dtype=torch.int32)[:, None, None].expand(
        tokens, 1, 32
    )
    ids, _, _ = pack_prefill_routes(
        score, token_ids, top_k=top_k, selected_experts=selected
    )
    # High expert bases exceed fp16's finite range; adjacent addresses must
    # still identify distinct rows, with no dropped or duplicated tokens.
    for expert in range(experts):
        routed = torch.where((selected == expert).any(1))[0]
        torch.testing.assert_close(ids[expert, : len(routed), 0].long(), routed)
        assert (ids[expert, len(routed) :] == tokens).all()


@pytest.mark.parametrize("scale", [1.0, -1.0, 0.0])
def test_prefill_preserves_selected_zero_weights(scale):
    x, score, gate, up, down = inputs(17)
    selected = torch.topk(score, 2, dim=-1).indices
    score[:, 0] = 0
    score *= scale
    token_ids = torch.arange(24, dtype=torch.int32)[:, None, None].expand(24, 1, 32)
    out = sparse_prefill(
        x,
        score,
        gate,
        up,
        down,
        token_ids,
        "silu",
        8,
        top_k=2,
        selected_experts=selected,
    )
    torch.testing.assert_close(out, dense_reference(x, score, gate, up, down, "silu"))
    ids, _, counts = pack_prefill_routes(
        score[:16], token_ids, 8, top_k=2, selected_experts=selected[:16]
    )
    assert counts[0, 0, 0] == 2
    torch.testing.assert_close(ids[0, :, 0], torch.arange(16, dtype=torch.int32))


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [3, 17, 35])
def test_prefill_matches_dense(tokens, activation):
    x, score, gate, up, down = inputs(tokens)
    out = sparse_prefill(
        x,
        score,
        gate,
        up,
        down,
        torch.arange(((tokens + 7) // 8) * 8, dtype=torch.int32),
        activation,
        8,
        top_k=2,
    )
    torch.testing.assert_close(
        out, dense_reference(x, score, gate, up, down, activation)
    )
    assert torch.isfinite(out).all()


def test_prefill_requires_caller_chunking():
    x, score, gate, up, down = inputs(17)
    with pytest.raises(ValueError, match="split prefill chunks at the caller"):
        sparse_prefill(
            x,
            score,
            gate,
            up,
            down,
            torch.arange(16, dtype=torch.int32),
            "silu",
            8,
            top_k=2,
        )


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("scale", [1.0, -1.0, 0.0])
@pytest.mark.parametrize("tokens", [1, 8, 32])
def test_decode_matches_dense(activation, scale, tokens):
    x, score, gate, up, down = inputs(tokens)
    score = score * scale
    out = sparse_decode(
        x, score, gate, up, down, torch.arange(4, dtype=torch.int32), activation
    )
    torch.testing.assert_close(
        out, dense_reference(x, score, gate, up, down, activation)
    )


def chunk_views(gate, up, down, chunks):
    """The CPU form of hf_common._moe_decode_weight_view for each pool."""
    experts, hidden, inter = gate.shape
    return (
        gate.reshape(experts * chunks, hidden // chunks, inter),
        up.reshape(experts * chunks, hidden // chunks, inter),
        down.reshape(experts, inter, chunks, hidden // chunks)
        .permute(0, 2, 1, 3)
        .reshape(experts * chunks, inter, hidden // chunks),
    )


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("scale", [1.0, -1.0, 0.0])
@pytest.mark.parametrize("tokens", [1, 8, 32])
@pytest.mark.parametrize("chunks", [2, 4])
def test_decode_chunked_matches_dense(activation, scale, tokens, chunks):
    x, score, gate, up, down = inputs(tokens)
    score = score * scale
    out = sparse_decode_chunked(
        x,
        score,
        *chunk_views(gate, up, down, chunks),
        torch.arange(4, dtype=torch.int32),
        chunks,
        activation,
    )
    torch.testing.assert_close(
        out, dense_reference(x, score, gate, up, down, activation)
    )


@pytest.mark.parametrize(
    "hidden, chunks", [(2816, 22), (2048, 32), (4096, 32), (64 * 7, 7)]
)
def test_decode_chunk_count_splits_whole_sticks(hidden, chunks):
    assert sparse_decode_chunk_count(hidden, 64, 32) == chunks


@pytest.mark.parametrize("devices", [4, 8])
def test_tensor_parallel_partial_sums(devices):
    x, score, gate, up, down = inputs(17)
    outputs = [
        sparse_prefill(
            x,
            score,
            g,
            u,
            d,
            torch.arange(24, dtype=torch.int32),
            "silu",
            8,
            top_k=2,
        )
        for g, u, d in zip(
            gate.chunk(devices, -1), up.chunk(devices, -1), down.chunk(devices, 1)
        )
    ]
    torch.testing.assert_close(
        sum(outputs), dense_reference(x, score, gate, up, down, "silu")
    )


def test_prefill_512_token_granularity():
    x, score, gate, up, down = inputs(513)
    actual = sparse_prefill(
        x,
        score,
        gate,
        up,
        down,
        torch.arange(1024, dtype=torch.int32),
        "silu",
        top_k=2,
    )
    torch.testing.assert_close(
        actual, dense_reference(x, score, gate, up, down, "silu")
    )


@pytest.mark.parametrize("mode", ["current", "sparse_prefill", "sparse"])
@pytest.mark.parametrize("prepared", [False, True])
def test_configure_sparse_moe_constants(monkeypatch, mode, prepared):
    from types import SimpleNamespace

    from hf_adapters.hf_common import configure_sparse_moe

    monkeypatch.setenv("SPYRE_MOE_IMPL", mode)
    block = torch.nn.Module()
    experts = (
        SimpleNamespace(gate_proj=torch.empty(128, 1, 1))
        if prepared
        else SimpleNamespace(gate_up_proj=torch.empty(128, 2, 1))
    )
    configure_sparse_moe(block, experts, 8)
    assert block._sparse_prefill == (mode != "current")
    assert block._sparse_decode == (mode == "sparse")
    assert not block.state_dict()
    if mode != "current":
        torch.testing.assert_close(
            block._moe_token_ids,
            torch.arange(8192, dtype=torch.int32)[:, None, None].expand(8192, 1, 32),
        )
        torch.testing.assert_close(
            block._moe_expert_ids, torch.arange(128, dtype=torch.int32)
        )
