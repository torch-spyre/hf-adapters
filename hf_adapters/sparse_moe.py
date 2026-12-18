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


import contextlib
import os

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
    capacity=None,
):
    tokens, experts = score.shape
    # Each expert's list holds ``capacity`` slots, a whole number of tiles; only
    # the ``tokens`` real rows are routed, and unwritten slots keep pad id
    # ``tokens`` (the zero input row and the accumulator's sink row).
    capacity = tokens if capacity is None else capacity
    if selected_experts is None:
        selected_experts = torch.topk(score.abs(), top_k, dim=-1).indices
    # Selected IDs retain membership when underflow or model scales zero a weight.
    membership = torch.ops.spyre.keep_by_index(
        torch.ones_like(
            score, dtype=torch.float32
        ),  # ty: ignore[invalid-argument-type]
        selected_experts,  # ty: ignore[invalid-argument-type]
        -1,  # ty: ignore[invalid-argument-type]
        0.0,  # ty: ignore[invalid-argument-type]
    )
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
    seed = expert_ids.to(torch.float32).reshape(1, experts) * capacity
    keys = positions + seed
    addresses = torch.topk(keys, top_k, dim=-1).values
    index = addresses.to(torch.int64)
    source = token_ids[:tokens]
    if source.ndim == 1:
        source = source[:, None, None].expand(tokens, 1, 32).contiguous()
    destination = torch.full(
        (experts * capacity, 32), tokens, dtype=token_ids.dtype, device=score.device
    )
    token_list = destination.index_put((index,), source)
    token_list = token_list.reshape(experts, capacity, 32)
    counts = counts.T.unsqueeze(-1).expand(experts, 1, 32).contiguous()
    # Sixteen zero-weight rows retain an even split for the bulk restickify.
    weights = F.pad(score, (0, 0, 0, 16)).unsqueeze(-1).expand(-1, -1, 64).contiguous()
    return token_list, weights, counts


def _token_split_hint(x):
    """Split the expert gate/up matmuls over the cores by token rows only.

    Left to itself, the cost model splits them along K as well ({mb: 16, in: 2}),
    which costs ~0.45 ms per expert tile (torch-spyre #6671): Gemma 4 26B-A4B
    layer 0 at 8192 tokens runs in 210 ms with it and 122 ms without. The down
    projection is better left to the cost model. Needs torch-spyre's fix for a
    hint inside a for_each_tile body (#5080); without it the hint has no effect.
    """
    if x.device.type != "spyre":
        return contextlib.nullcontext()
    from torch_spyre._inductor import config as spyre_config
    from torch_spyre._inductor import spyre_hint

    return spyre_hint(work_div={"T": spyre_config.sencores})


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
    capacity=None,
):
    from torch_spyre._inductor.wsr import for_each_tile

    tokens, hidden = x.shape
    ids, weights, counts = pack_prefill_routes(
        score,
        token_ids,
        granularity,
        top_k=top_k,
        selected_experts=selected_experts,
        expert_ids=expert_ids,
        capacity=capacity,
    )
    x_pad = F.pad(x, (0, 0, 0, 1))
    if x.device.type == "spyre":
        from torch_spyre._C import DataFormats, SpyreTensorLayout

        stick = 128 // x.element_size()
        # Keep token rows outermost so gathers and scatters share the accumulator.
        accumulator_layout = SpyreTensorLayout(
            [tokens + 1, (hidden + stick - 1) // stick, stick],
            [hidden, stick, 1],
            (
                DataFormats.SEN169_FP16
                if x.dtype == torch.float16
                else DataFormats.IEEE_FP32
            ),
            {(0,): tokens + 1, (1, 2): hidden},
        )
        accumulator = torch.full(  # type: ignore[call-overload]
            (tokens + 1, hidden),
            0.0,
            dtype=x.dtype,
            device=x.device,
            device_layout=accumulator_layout,
        )
    else:
        accumulator = x.new_zeros((tokens + 1, hidden))

    def expert_body(acc, tiles):
        x_pad, id_pool, weight_pool, count, g, u, d = tiles
        id_tiles = id_pool.squeeze(0).reshape(-1, granularity, 32)
        weight_pool = weight_pool.squeeze(1)
        g, u, d = g.squeeze(0), u.squeeze(0), d.squeeze(0)

        def token_body(partial, token_tiles):
            x_pad, ids, weight_pool, g, u, d = token_tiles
            ids = ids.squeeze(0)[:, 0].to(torch.int64)
            inputs = x_pad.index_select(0, ids)
            with _token_split_hint(inputs):
                gate_out = inputs @ g
                up_out = inputs @ u
            activated = _activate(gate_out, up_out, activation)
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
        init=accumulator,
    )
    return result[:tokens]


def sparse_prefill_granularity(tokens):
    """Expert-tile rows for a prefill chunk of ``tokens``: the largest power of two
    at most ``tokens / 8``, from 64 to 512.

    Every expert visits at least one tile, so shorter chunks pay less with
    smaller tiles; longer ones amortize the per-tile cost better with larger.
    Gemma 4 26B-A4B layer 0, with nested tile-copy elision (torch-spyre#7339),
    best tile and ms: 64 at 256 and 512 tokens (28.7, 29.6), 128 at 1024 and
    1536 (32.2, 33.2), 256 at 2048 to 3072 (35.6 to 38.9), 512 from 4096 (50.4;
    74.8 at 8192). ``SPYRE_MOE_SPARSE_GRANULARITY`` overrides it.
    """
    override = os.getenv("SPYRE_MOE_SPARSE_GRANULARITY")
    if override:
        return int(override)
    return max(64, min(512, 1 << max((tokens // 8).bit_length() - 1, 0)))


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
    tokens = x.shape[0]
    capacity = ((tokens + granularity - 1) // granularity) * granularity
    if tokens > token_ids.shape[0]:
        raise ValueError(
            f"prefill chunk needs {tokens} token-id rows, but only "
            f"{token_ids.shape[0]} are prepared; split prefill chunks at the caller"
        )
    if selected_experts is None:
        selected_experts = torch.topk(score.abs(), top_k, dim=-1).indices
    selected_experts = selected_experts.to(torch.float32)
    # Only real rows are routed: each expert list is padded to whole tiles by
    # its capacity instead of by synthetic rows that would join real experts.
    result = sparse_prefill_chunk(
        x,
        score,
        gate,
        up,
        down,
        token_ids,
        activation,
        granularity,
        top_k=top_k,
        selected_experts=selected_experts,
        expert_ids=expert_ids,
        capacity=capacity,
    )
    return result


def pack_decode_routes(score, expert_ids):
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
    # With an integral padval torch-spyre returns the positions as an index (host
    # int32, device fp32; torch-spyre#7172) that converts to nothing else, so it is
    # used as given. Only a float result (an earlier torch-spyre, or the CPU
    # reference) needs converting. Unselected experts all land on the sink row.
    rows = positions[:, 0]
    if rows.is_floating_point():
        rows = rows.to(torch.int64)
    ids = torch.full(
        (score.shape[1] + 1, 32),
        score.shape[1],
        dtype=expert_ids.dtype,
        device=score.device,
    ).index_put(
        (rows,),
        expert_ids[:, None].expand(-1, 32).clone(memory_format=torch.contiguous_format),
    )
    return ids[: score.shape[1], 0], count


def sparse_decode(x, score, gate, up, down, expert_ids, activation):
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
    # Expert-major routing weights, laid out once before the loop: each trip then
    # gathers one contiguous row instead of a column across the batch's sticks
    # (that indirect restickify inside the loop failed to lower at batch 8).
    score_by_expert = score.T.contiguous()

    def expert_body(acc, tiles):
        x, weight, g, u, d = tiles
        weight = weight.squeeze(0)[:, None]
        activated = _activate(x @ g.squeeze(0), x @ u.squeeze(0), activation)
        return acc + ((activated @ d.squeeze(0)) * weight).to(acc.dtype), None

    result, _ = for_each_tile(
        expert_body,
        (x, score_by_expert, gate, up, down),
        dims=(None, Gather(0, ids), Gather(0, ids), Gather(0, ids), Gather(0, ids)),
        tile_size=1,
        init=torch.zeros_like(x),
        active_count=count.abs(),
    )
    return result


def sparse_decode_chunk_count(hidden, stick, cores):
    """Most stick-aligned hidden chunks that the cores can split, at most ``cores``.

    A one-expert weight gather has a single index, which work division cannot split:
    the whole expert then streams through one core. Gathering it as ``chunks``
    slices of the hidden dim gives the gather that many indices to split.
    """
    sticks = hidden // stick
    return max(d for d in range(1, min(sticks, cores) + 1) if sticks % d == 0)


def sparse_decode_chunked(
    x, score, gate_chunks, up_chunks, down_chunks, expert_ids, chunks, activation
):
    """sparse_decode with each selected expert gathered as ``chunks`` hidden slices.

    ``gate_chunks``/``up_chunks`` are ``[E*chunks, H/chunks, M]`` and ``down_chunks``
    is ``[E*chunks, M, H/chunks]``: views of the expert pools, entry ``e*chunks + c``
    being slice ``c`` of expert ``e``. Gemma 4 26B-A4B layer 0 (22 chunks): batch 8
    goes from 29.5 to 9.3 ms, batch 1 from 4.9 to 1.7 ms.
    """
    from torch_spyre._inductor.wsr import Gather, for_each_tile

    ids, count = pack_decode_routes(score, expert_ids)
    experts = score.shape[1]
    batch, hidden = x.shape
    part = hidden // chunks
    score_by_expert = score.T.contiguous()
    # [chunks, B, H/chunks]: slice c of every row is the c-th hidden slice.
    x_chunks = x.reshape(batch, chunks, part).transpose(0, 1).contiguous()
    # One chunk offset per stick (lane 0 is read), as for the prefill token ids: an
    # index packed into the lanes of one stick cannot be split across cores.
    offsets = (
        torch.arange(chunks, dtype=torch.int32, device=x.device)[:, None]
        .expand(chunks, 32)
        .contiguous()
    )

    def expert_body(acc, tiles):
        expert, weight, x_chunks, offsets, g, u, d = tiles
        rows = (expert.reshape(1, 1).to(offsets.dtype) * chunks + offsets)[:, 0]
        rows = rows.to(torch.int64)
        gate_out = torch.bmm(x_chunks, g.index_select(0, rows)).sum(0)
        up_out = torch.bmm(x_chunks, u.index_select(0, rows)).sum(0)
        activated = _activate(gate_out, up_out, activation)
        parts = torch.bmm(
            activated.unsqueeze(0).expand(chunks, -1, -1), d.index_select(0, rows)
        )
        # Accumulated as [chunks, B, H/chunks]; it becomes [B, H] once, after the loop.
        return acc + (parts * weight.reshape(1, batch, 1)).to(acc.dtype), None

    # A count of 0 visits one slot (the 0->1 count rule), which holds the pad id E;
    # every routing weight is then 0, so any real expert adds nothing.
    ids = ids.clamp_max(experts - 1).to(torch.int64)
    if x.device.type == "cpu":
        # CPU runs the static loop even with active_count: visit the selected prefix.
        acc = torch.zeros_like(x_chunks)
        for j in range(int(count.reshape(-1)[0].abs())):
            expert = ids[j : j + 1]
            tiles = (expert, score_by_expert[expert], x_chunks, offsets)
            acc, _ = expert_body(acc, (*tiles, gate_chunks, up_chunks, down_chunks))
        return acc.transpose(0, 1).reshape(batch, hidden)

    result, _ = for_each_tile(
        expert_body,
        (ids[:, None], score_by_expert, x_chunks, offsets)
        + (gate_chunks, up_chunks, down_chunks),
        dims=(0, Gather(0, ids), None, None, None, None, None),
        tile_size=1,
        init=torch.zeros_like(x_chunks),
        active_count=count.abs(),
    )
    if batch == 1:
        # [chunks, 1, H/chunks] is already [1, H] in memory order; the general
        # transpose+reshape view of a for_each_tile result is dropped at batch 1.
        return result.reshape(batch, hidden)
    return result.transpose(0, 1).reshape(batch, hidden)
