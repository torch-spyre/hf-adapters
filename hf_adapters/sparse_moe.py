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


"""Revised RFC 48: expert-major token lists and device-counted expert tiles.

The matching spyre-inference module has the same implementation. Indirect
indices remain logical indices; the backend inserts index-to-address conversion.
"""

import torch
import torch.nn.functional as F


def pack_prefill_routes(
    score,
    token_ids,
    granularity=512,
    *,
    top_k=8,
    selected_experts=None,
    expert_ids=None,
):
    """A11–A19: scatter T*K token sticks and keep weights in token order.

    Explicit selected ids preserve membership when model scales or fp16
    underflow make a selected weight zero. For positive weights this gives
    the same scan positions as the RFC's non-zero score scan.
    """
    tokens, experts = score.shape
    if selected_experts is None:
        selected_experts = torch.topk(score.abs(), top_k, dim=-1).indices
    membership = torch.ops.spyre.keep_by_index(
        torch.ones_like(score),  # ty: ignore[invalid-argument-type]
        selected_experts,  # ty: ignore[invalid-argument-type]
        -1,  # ty: ignore[invalid-argument-type]
        0.0,  # ty: ignore[invalid-argument-type]
    ).to(torch.float32)
    positions = torch.ops.spyre.non_zero_pos_to_idx(
        membership,
        dim=0,  # ty: ignore[invalid-argument-type]
        padval=float("-inf"),  # ty: ignore[invalid-argument-type]
    )
    counts = torch.ops.spyre.count_non_zero_div_ceil(
        membership,
        divisor=granularity,  # ty: ignore[invalid-argument-type]
        dim=0,  # ty: ignore[invalid-argument-type]
    )
    if expert_ids is None:
        expert_ids = torch.arange(experts, dtype=torch.float32, device=score.device)
    seed = expert_ids.to(torch.float32).reshape(1, experts) * tokens
    keys = positions + seed
    addresses = torch.topk(keys, top_k, dim=-1).values
    # aten.scatter requires logical int64; Spyre stores these as int32.
    index = addresses.to(torch.int64).reshape(-1, 1).expand(-1, 32)
    source = token_ids[:tokens]
    if source.ndim == 1:
        source = source[:, None, None].expand(tokens, 1, 32).contiguous()
    source = source.expand(tokens, top_k, 32)
    destination = torch.full(
        (experts * tokens, 32), tokens, dtype=token_ids.dtype, device=score.device
    )
    token_list = destination.scatter(0, index, source.reshape(-1, 32))
    token_list = token_list.reshape(experts, tokens, 32)
    counts = counts.T.unsqueeze(-1).expand(experts, 1, 32).contiguous()
    # A17w uses df16 sticks. The pad token's weight is zero, and 16 extra
    # rows retain an even work split for the bulk restickify.
    weights = F.pad(score, (0, 0, 0, 16)).unsqueeze(-1).expand(-1, -1, 64).contiguous()
    return token_list, weights, counts


def _activate(gate_out, up_out, activation):
    if activation == "silu":
        return F.silu(gate_out) * up_out
    if activation == "gelu_tanh":
        return F.gelu(gate_out, approximate="tanh") * up_out
    raise ValueError(f"unsupported MoE activation: {activation!r}")


def sparse_prefill_chunk(
    x,
    score,
    gate,
    up,
    down,
    token_ids,
    activation,
    granularity=512,
    *,
    top_k=8,
    selected_experts=None,
    expert_ids=None,
):
    """A21–A32: per-expert active_count loop, gather weights in each tile."""
    from torch_spyre._inductor.wsr import for_each_tile

    tokens, hidden = x.shape
    ids, weights, counts = pack_prefill_routes(
        score,
        token_ids,
        granularity,
        top_k=top_k,
        selected_experts=selected_experts,
        expert_ids=expert_ids,
    )
    x_pad = F.pad(x, (0, 0, 0, 1))

    def expert_body(acc, tiles):
        x_pad, id_pool, weight_pool, count, g, u, d = tiles
        id_tiles = id_pool.squeeze(0).reshape(-1, granularity, 32)
        weight_pool = weight_pool.squeeze(1)
        g, u, d = g.squeeze(0), u.squeeze(0), d.squeeze(0)

        def token_body(partial, token_tiles):
            x_pad, ids, weight_pool, g, u, d = token_tiles
            ids = ids.squeeze(0)[:, 0].to(torch.int64)
            inputs = x_pad.index_select(0, ids)
            activated = _activate(inputs @ g, inputs @ u, activation)
            weight = weight_pool.index_select(0, ids)[:, :1]
            weighted = ((activated @ d) * weight).to(partial.dtype)
            updated = partial.index_select(0, ids) + weighted
            return partial.scatter(0, ids[:, None].expand_as(updated), updated), None

        result, _ = for_each_tile(
            token_body,
            (x_pad, id_tiles, weight_pool, g, u, d),
            dims=(None, 0, None, None, None, None),
            tile_size=1,
            init=acc,
            active_count=count.squeeze(0).abs(),
        )
        return result, None

    result, _ = for_each_tile(
        expert_body,
        (x_pad, ids, weights, counts, gate, up, down),
        dims=(None, 0, 1, 0, 0, 0, 0),
        tile_size=1,
        init=x.new_zeros((tokens + 1, hidden)),
    )
    return result[:tokens]


def sparse_prefill(
    x,
    score,
    gate,
    up,
    down,
    token_ids,
    activation,
    granularity=512,
    *,
    top_k=8,
    selected_experts=None,
    expert_ids=None,
):
    """Process bounded chunks, then remove the last chunk's padding."""
    from torch_spyre._inductor.wsr import for_each_tile

    tokens, hidden = x.shape
    if selected_experts is None:
        selected_experts = torch.topk(score.abs(), top_k, dim=-1).indices
    chunk = min(
        token_ids.shape[0], ((tokens + granularity - 1) // granularity) * granularity
    )
    padded = ((tokens + chunk - 1) // chunk) * chunk
    x_tiles = F.pad(x, (0, 0, 0, padded - tokens)).reshape(-1, chunk, hidden)
    score_tiles = F.pad(score, (0, 0, 0, padded - tokens)).reshape(
        -1, chunk, gate.shape[0]
    )
    # Padding rows still need K distinct valid keys for the token-view top-k.
    selected_experts = torch.cat(
        (selected_experts, selected_experts[:1].expand(padded - tokens, -1)), dim=0
    )
    selected_tiles = selected_experts.reshape(-1, chunk, top_k)
    if expert_ids is None:
        expert_ids = torch.arange(gate.shape[0], dtype=torch.float32, device=x.device)

    def chunk_body(carry, tiles):
        x_tile, score_tile, selected, gate, up, down, token_ids, expert_ids = tiles
        out = sparse_prefill_chunk(
            x_tile.squeeze(0),
            score_tile.squeeze(0),
            gate,
            up,
            down,
            token_ids,
            activation,
            granularity,
            top_k=top_k,
            selected_experts=selected.squeeze(0),
            expert_ids=expert_ids,
        )
        return None, out.unsqueeze(0)

    _, result = for_each_tile(
        chunk_body,
        (x_tiles, score_tiles, selected_tiles, gate, up, down, token_ids, expert_ids),
        dims=(0, 0, 0, None, None, None, None, None),
        tile_size=1,
        out_dim=0,
    )
    return result.reshape(padded, hidden)[:tokens]


def pack_decode_routes(score, expert_ids):
    """B8–B16: selected-expert union and its FP32 active count."""
    # Carry the dummy stick through the reduction and FP32 conversion.
    selected = score.abs().unsqueeze(-1).expand(-1, -1, 32).contiguous()
    selected = selected.amax(0).to(torch.float32)
    positions = torch.ops.spyre.non_zero_pos_to_idx(
        selected,
        dim=0,  # ty: ignore[invalid-argument-type]
        padval=score.shape[1],
    )
    count = torch.ops.spyre.count_non_zero_div_ceil(
        selected,
        divisor=1,  # ty: ignore[invalid-argument-type]
        dim=0,  # ty: ignore[invalid-argument-type]
    )
    ids = torch.full(
        (score.shape[1] + 1, 32),
        score.shape[1],
        dtype=expert_ids.dtype,
        device=score.device,
    ).scatter(0, positions.to(torch.int64), expert_ids[:, None].expand(-1, 32))
    return ids[: score.shape[1], 0], count


def sparse_decode(x, score, gate, up, down, expert_ids, activation):
    """B18–B25: whole batch per selected expert; count stays on device."""
    from torch_spyre._inductor.wsr import Gather, for_each_tile

    ids, count = pack_decode_routes(score, expert_ids)
    if x.device.type == "cpu":
        # CPU runs the static loop even with active_count. A zero expert
        # makes the unvisited suffix harmless without padding device pools.
        gate = torch.cat((gate, torch.zeros_like(gate[:1])), dim=0)
        up = torch.cat((up, torch.zeros_like(up[:1])), dim=0)
        down = torch.cat((down, torch.zeros_like(down[:1])), dim=0)
        score = F.pad(score, (0, 1))
    else:
        # Only visited entries matter on device; this also makes the 0->1
        # count rule safe if all model-specific output scales are zero.
        ids = ids.clamp_max(gate.shape[0] - 1)
    ids = ids.to(torch.int64)

    def expert_body(acc, tiles):
        x, weight, g, u, d = tiles
        activated = _activate(x @ g.squeeze(0), x @ u.squeeze(0), activation)
        return acc + ((activated @ d.squeeze(0)) * weight).to(acc.dtype), None

    result, _ = for_each_tile(
        expert_body,
        (x, score, gate, up, down),
        dims=(None, Gather(1, ids), Gather(0, ids), Gather(0, ids), Gather(0, ids)),
        tile_size=1,
        init=torch.zeros_like(x),
        active_count=count.abs(),
    )
    return result
