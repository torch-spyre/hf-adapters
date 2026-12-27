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

"""Grouped Mamba-2 recurrence for Spyre, shared by HF mixer variants.

The packed in-projection is [gate | x | B | C | dt | padding]. A token
has one dt per head and shares B and C within each group of heads. Only the time
projection needs padding for full-stick heads. Half-stick heads use
duplicated channels; 80-wide heads are zero-padded to two sticks.
Prefill uses one structured state space duality (SSD) graph per stick of
tokens. Decode uses the single-step recurrence.

State is [batch, heads, head_dim, state_size]. Two fp16 tensors carry its
high and low parts between fp32 updates, as in the DeltaNet core. Pack
them into a rank-3 tensor so prefill slices only the rank-4 attention KV
caches, never the recurrent state.
"""

import torch
import torch.nn.functional as F
from torch import nn

from hf_adapters import _qwen_commons as recurrent
from hf_adapters.hf_common import BLOCK_SIZE, SpyreUnsupportedModelError


def token_step(
    projected,
    mask,
    history,
    state,
    taps,
    bias,
    expand,
    neg_a,
    dt_bias,
    skip,
    eye,
):
    """Single-token recurrence, traced inside the caller's decode graph."""
    batch = projected.shape[0]
    heads, _, width = neg_a.shape
    dim = eye.shape[0]
    inner = heads * dim
    channels = history.shape[-1]
    group_width = (channels - inner) // 2
    groups = group_width // width
    sequences = batch * groups
    per_group = heads // groups
    row = projected[:, 0]
    raw = row[:, inner : inner + channels]
    acc = raw.float() * taps[-1].float() + bias.float()
    for lag in range(history.shape[1]):
        acc = acc + history[:, lag].float() * taps[lag].float()
    history = torch.cat((history[:, 1:], raw.unsqueeze(1)), dim=1)
    # Even a zero input produces nonzero convolution bias on left padding.
    valid = mask[:, 0]
    xbc = recurrent._silu(acc) * valid.float()
    x = xbc[:, :inner].reshape(batch, heads, dim)
    b = xbc[:, inner : inner + group_width].reshape(sequences, 1, 1, width)
    c = xbc[:, inner + group_width :].reshape(sequences, 1, 1, width)

    # Replicate each projected time step across a stick before fp32 math,
    # as in the DeltaNet gate path. All state arithmetic stays in fp32.
    time = row[:, inner + channels :] @ expand.to(row.dtype)
    dt = recurrent._softplus(
        time.reshape(batch, heads, 1, width).float() + dt_bias.float()
    )
    decay = recurrent._exp_nonpos(neg_a.float() * dt)
    hi_lo = state.reshape(2, batch, heads, dim, width)
    s = recurrent.join_hilo(hi_lo[0], hi_lo[1])
    identity = eye.float()
    # Identity reductions switch between rows and columns without a
    # partial-stick transpose or an fp32 matmul on Spyre.
    column = (identity * x.unsqueeze(2)).sum(-1, keepdim=True)
    # Flatten batch and group together so each B/C row broadcasts only
    # across its own contiguous run of heads.
    if groups > 1:
        dt = dt.reshape(sequences, per_group, 1, width)
        decay = decay.reshape_as(dt)
        column = column.reshape(sequences, per_group, dim, 1)
        s = s.reshape(sequences, per_group, dim, width)
    s = s * decay + column * (dt * b)
    y = ((s * c).sum(-1, keepdim=True) * identity).sum(-2)
    if groups > 1:
        y = y.reshape(batch, heads, dim)
    y = y + skip.float() * x
    hi, lo = recurrent._split_in_graph(s)
    state = torch.cat((hi, lo), dim=0).reshape_as(state)
    return (
        y.reshape(batch, 1, inner).to(projected.dtype),
        history,
        state,
    )


def _chunk_scan(
    projected, mask, history, state, taps, bias, neg_a, dt_bias, skip, lower, identity
):
    """One 64-token SSD chunk, including the state from the preceding chunk."""
    batch, length, _ = projected.shape
    heads, _, width = neg_a.shape
    dim = skip.shape[-1]
    inner = heads * dim
    channels = history.shape[-1]
    group_width = (channels - inner) // 2
    groups = group_width // width
    sequences = batch * groups
    per_group = heads // groups
    dtype = projected.dtype
    raw = projected[:, :, inner : inner + channels]
    window = torch.cat((history, raw), dim=1)
    acc = raw.float() * taps[-1].float() + bias.float()
    for lag in range(history.shape[1]):
        acc = acc + window[:, lag : lag + length].float() * taps[lag].float()
    xbc = (recurrent._silu(acc) * mask.float()).to(dtype)
    x = xbc[:, :, :inner].reshape(batch, length, heads, dim).transpose(1, 2)
    b = xbc[:, :, inner : inner + group_width]
    c = xbc[:, :, inner + group_width :]
    if groups > 1:

        def group_rows(rows):
            return (
                rows.reshape(batch, length, groups, width)
                .transpose(1, 2)
                .reshape(sequences, length, width)
            )

        b, c = group_rows(b), group_rows(c)
        x = x.reshape(sequences, per_group, length, dim)

    # log_a is [batch, heads, time]. The triangular reduction computes
    # prefix sums on device. Identity reductions convert rows to columns
    # and back without transposing an fp32 partial stick. For j <= i,
    # decay[i,j] = exp(prefix[i] - prefix[j]); mask before exp as well
    # so its argument is never positive, even for the discarded triangle.
    time = projected[:, :, inner + channels :].transpose(1, 2)[:, :heads]
    dt = recurrent._softplus(time.float() + dt_bias[:, 0, :length].float())
    log_a = dt * neg_a[:, 0, :length].float()
    causal = lower.float()
    eye = identity.float()
    # Treat each (sequence, head) as one independent scan. A rank-four
    # broadcast against a rank-two mask has incompatible Spyre layouts
    # when the batch dimension is non-singleton.
    log_a = log_a.reshape(-1, length)
    prefix = (log_a.unsqueeze(-2) * causal).sum(-1, keepdim=True)
    prefix_row = (prefix * eye).sum(-2, keepdim=True)
    decay = recurrent._exp_nonpos((prefix - prefix_row) * causal) * causal
    dt_column = (dt.reshape(-1, 1, length) * eye).sum(-1, keepdim=True)
    weights = (decay[:, -1:, :] * eye).sum(-1, keepdim=True)
    decay = decay.reshape(sequences, per_group, length, length)
    dt_column = dt_column.reshape(sequences, per_group, length, 1)
    weights = weights.reshape(sequences, per_group, length, 1)

    # (C @ B.T) is shared within a group. Weight it by the per-head
    # causal decay before applying the discretized inputs, dt * X.
    scaled_x = (x.float() * dt_column).to(dtype)
    cb = torch.bmm(c, b.transpose(1, 2)).unsqueeze(1)
    local = (cb.float() * decay).to(dtype) @ scaled_x

    # The previous chunk contributes C @ state.T, decayed up to each
    # output position. Keep the incoming state in fp32 for the update.
    packed = state.reshape(2, sequences, per_group, dim, width)
    incoming = recurrent.join_hilo(packed[0], packed[1])
    read = c.unsqueeze(1) @ incoming.to(dtype).transpose(-1, -2)
    carry = recurrent._exp_nonpos(prefix).reshape(sequences, per_group, length, 1)
    y = local.float() + carry * read.float()
    if groups > 1:
        y = y.reshape(batch, heads, length, dim)
        x = x.reshape(batch, heads, length, dim)
    y = y + x.float() * skip[:, None, :].float()

    # The last row of the decay matrix weights each input's contribution
    # to the next chunk's initial state.
    update = (scaled_x.float() * weights).to(dtype).transpose(-1, -2) @ b.unsqueeze(1)
    final = carry[:, :, -1:, :] * incoming + update.float()
    hi, lo = recurrent._split_in_graph(final)
    output = y.to(dtype).transpose(1, 2).reshape(batch, length, inner)
    # Prefill shares these tensors with later chunks and decode, even
    # when the scheduler passes shallow copies of the cache lists.
    history.copy_(raw[:, -history.shape[1] :])
    state.copy_(torch.cat((hi, lo), dim=0).reshape_as(state))
    return output


def allocate_state(mixer, batch_size, dtype, device):
    history = torch.zeros(
        batch_size,
        mixer.conv_kernel_size - 1,
        mixer.conv_dim,
        device=device,
        dtype=recurrent.core_dtype(dtype),
    )
    state = torch.zeros(
        2 * batch_size * mixer.num_heads,
        mixer.head_dim,
        mixer.ssm_state_size,
        device=device,
        dtype=torch.float16,
    )
    return history, state


def _pad_nano_heads(mixer):
    """Zero-pad each 80-wide Nano head to two sticks at load time.

    Only gate and x carry per-channel data. B, C and dt retain their
    original offsets relative to the end of the packed projections.
    """
    dim = mixer.head_dim
    padded = 2 * BLOCK_SIZE
    inner = mixer.intermediate_size
    new_inner = mixer.num_heads * padded
    extra = new_inner - inner

    def pad_rows(weight, rows):
        source = weight.detach()
        padded_rows = rows // dim * padded
        dest = source.new_zeros(
            (padded_rows + source.shape[0] - rows, *source.shape[1:])
        )
        prefix = dest[:padded_rows].unflatten(0, (-1, padded))
        prefix[:, :dim].copy_(source[:rows].unflatten(0, (-1, dim)))
        dest[padded_rows:].copy_(source[rows:])
        return nn.Parameter(dest, requires_grad=False)

    proj = mixer.in_proj
    proj.weight = pad_rows(proj.weight, 2 * inner)
    proj.out_features += 2 * extra
    conv = mixer.conv1d
    conv.weight = pad_rows(conv.weight, inner)
    if conv.bias is not None:
        conv.bias = pad_rows(conv.bias, inner)
    mixer.conv_dim += extra
    conv.in_channels = conv.out_channels = conv.groups = mixer.conv_dim

    # Padded mean square is r times the original. Scale epsilon by r
    # and the gain by sqrt(r) to keep the stock gated RMSNorm equivalent.
    ratio = dim / padded
    norm = mixer.norm
    norm.weight = pad_rows(norm.weight, inner)
    norm.weight.mul_(ratio**0.5)
    norm.variance_epsilon *= ratio
    norm.group_size = new_inner // mixer.n_groups
    out = mixer.out_proj
    weight = out.weight.detach()
    out.weight = nn.Parameter(
        F.pad(weight.unflatten(1, (-1, dim)), (0, padded - dim)).flatten(1),
        requires_grad=False,
    )
    out.in_features = new_inner
    mixer.head_dim = padded
    mixer.intermediate_size = new_inner


def _widen_half_stick_heads(mixer):
    """Duplicate every 32-wide head channel to fill a Spyre stick.

    Duplicate both gate and x so the gated RMSNorm sees the same mean
    square. Select one copy in out_proj. B, C and dt are shared across
    channels and stay unchanged.
    """
    inner = mixer.intermediate_size

    def widen(weight, rows):
        prefix = weight[:rows].repeat_interleave(2, dim=0)
        return nn.Parameter(torch.cat((prefix, weight[rows:])), requires_grad=False)

    proj = mixer.in_proj
    proj.weight = widen(proj.weight.detach(), 2 * inner)
    proj.out_features += 2 * inner
    conv = mixer.conv1d
    conv.weight = widen(conv.weight.detach(), inner)
    if conv.bias is not None:
        conv.bias = widen(conv.bias.detach(), inner)
    mixer.conv_dim += inner
    conv.in_channels = conv.out_channels = conv.groups = mixer.conv_dim
    mixer.head_dim *= 2
    mixer.intermediate_size *= 2
    mixer.norm.weight = widen(mixer.norm.weight.detach(), inner)
    mixer.norm.group_size *= 2
    out = mixer.out_proj
    weight = out.weight.detach()
    out.weight = nn.Parameter(
        torch.stack((weight, torch.zeros_like(weight)), dim=-1).flatten(1),
        requires_grad=False,
    )
    out.in_features *= 2


def prepare_mixer(mixer, device):
    """Pad the time projection and materialize immutable per-layer constants."""
    heads, dim, width = mixer.num_heads, mixer.head_dim, mixer.ssm_state_size
    if (
        mixer.n_groups < 1
        or heads % mixer.n_groups
        or (dim not in (BLOCK_SIZE // 2, 80) and dim % BLOCK_SIZE)
        or width % BLOCK_SIZE
        or mixer.activation != "silu"
        or not 2 <= mixer.conv_kernel_size <= BLOCK_SIZE + 1
        or mixer.in_proj.bias is not None
        or mixer.time_step_limit is None
        or tuple(mixer.time_step_limit) != (0.0, float("inf"))
    ):
        raise SpyreUnsupportedModelError(
            "Mamba-2 requires equal groups, 32-wide, 80-wide or stick-aligned heads, stick-aligned states, "
            f"SiLU, a convolution width of 2 to {BLOCK_SIZE + 1}, bias-free projections and unrestricted dt"
        )
    if dim == BLOCK_SIZE // 2:
        _widen_half_stick_heads(mixer)
    elif dim == 80:
        _pad_nano_heads(mixer)
    dim = mixer.head_dim
    padding = -heads % BLOCK_SIZE
    if padding:
        proj = mixer.in_proj
        proj.weight = nn.Parameter(
            F.pad(proj.weight.detach(), (0, 0, 0, padding)), requires_grad=False
        )
        proj.out_features += padding
    taps = mixer.conv1d.weight.detach()[:, 0].T
    bias = mixer.conv1d.bias
    expand = torch.eye(heads + padding)[:, :heads].repeat_interleave(width, dim=1)
    constants = (
        taps,
        bias if bias is not None else torch.zeros_like(taps[0]),
        expand,
        -mixer.A_log.float().exp()[:, None, None].expand(heads, 1, width),
        mixer.dt_bias[:, None, None].expand(heads, 1, width),
        mixer.D[:, None].expand(heads, dim),
        torch.eye(dim),
    )
    dtype = torch.float32 if torch.device(device).type == "cpu" else torch.float16
    mixer._spyre_constants = tuple(
        t.detach().contiguous().to(dtype).to(device) for t in constants
    )
    mixer._spyre_chunk = torch.compile(_chunk_scan, dynamic=False, fullgraph=True)
    mixer._spyre_triangles = (
        torch.ones(BLOCK_SIZE, BLOCK_SIZE, dtype=dtype).tril().to(device),
        torch.eye(BLOCK_SIZE, dtype=dtype).to(device),
    )


def run_scan(mixer, projected, mask, history, state):
    """Run the separately compiled SSD graph for one prefill chunk."""
    if projected.shape[1] != BLOCK_SIZE:
        raise ValueError(f"Mamba-2 prefill requires {BLOCK_SIZE}-token chunks")
    taps, bias, _, neg_a, dt_bias, skip, _ = mixer._spyre_constants
    return mixer._spyre_chunk(
        projected,
        mask,
        history,
        state,
        taps,
        bias,
        neg_a,
        dt_bias,
        skip,
        *mixer._spyre_triangles,
    )
