# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from hf_adapters.hf_qwen3_5_moe import _moe_prefill_routing, _router_topk_cpu


@pytest.mark.parametrize(
    "experts,used,width",
    [(300, [0, 257, 299], 32), (37, list(range(34)), 37), (8, list(range(8)), 8)],
)
def test_compact_routes_recover_dense_weights_in_expert_order(experts, used, width):
    # Each token prefers a prescribed pair; expert zero is both active and
    # the padding ID. IDs above 256 must survive transport exactly.
    x = torch.full((len(used), experts), -8.0, dtype=torch.bfloat16)
    for t, expert in enumerate(used):
        x[t, expert] = 3
        x[t, used[t - 1]] = 1
    gate = torch.eye(experts, dtype=x.dtype)
    mlp = SimpleNamespace(gate=SimpleNamespace(weight=gate))
    route, ids = _moe_prefill_routing(x, mlp, 2, 64)
    assert route.shape == (len(x), width)
    assert ids.shape == (width, 64)
    assert torch.equal(ids, ids[:, :1].expand_as(ids))
    assert ids[: len(used), 0].tolist() == used
    assert route[:, len(used) :].count_nonzero() == 0
    w, selected = _router_topk_cpu(x, gate, 2)
    dense = torch.zeros_like(x).scatter_(1, selected, w)
    restored = torch.zeros_like(x).scatter_add_(
        1, ids[:, 0].long().expand_as(route), route
    )
    assert torch.equal(restored, dense)
