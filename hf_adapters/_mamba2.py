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

"""Single-group Mamba-2 recurrence for Spyre, shared by HF mixer variants.

The packed in-projection is [gate | x | B | C | dt | padding]. A token
has one dt per head and shares B and C across all heads. Only the time
projection needs padding. A one-hot selector reads a token and writes
its output without taking partial-stick slices outside compiled regions.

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


def _token_step(
    projected,
    mask,
    selector,
    output,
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
    """Consume one row, retaining the convolution and selective state on device."""
    batch = projected.shape[0]
    heads, _, width = neg_a.shape
    dim = eye.shape[0]
    inner = heads * dim
    channels = inner + 2 * width
    row = (projected * selector).sum(1)
    raw = row[:, inner : inner + channels]
    acc = raw.float() * taps[-1].float() + bias.float()
    for lag in range(history.shape[1]):
        acc = acc + history[:, lag].float() * taps[lag].float()
    history = torch.cat((history[:, 1:], raw.unsqueeze(1)), dim=1)
    # Even a zero input produces nonzero convolution bias on left padding.
    valid = (mask * selector).sum(1)
    xbc = recurrent._silu(acc) * valid.float()
    x = xbc[:, :inner].reshape(batch, heads, dim)
    b = xbc[:, inner : inner + width].reshape(batch, 1, 1, width)
    c = xbc[:, inner + width :].reshape(batch, 1, 1, width)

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
    s = s * decay + column * (dt * b)
    y = ((s * c).sum(-1, keepdim=True) * identity).sum(-2)
    y = y + skip.float() * x
    hi, lo = recurrent._split_in_graph(s)
    state = torch.cat((hi, lo), dim=0).reshape_as(state)
    return (
        output + selector * y.reshape(batch, 1, inner).to(output.dtype),
        history,
        state,
    )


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


def prepare_mixer(mixer, device):
    """Pad the time projection and materialize immutable per-layer constants."""
    heads, dim, width = mixer.num_heads, mixer.head_dim, mixer.ssm_state_size
    if (
        mixer.n_groups != 1
        or dim % BLOCK_SIZE
        or width % BLOCK_SIZE
        or mixer.activation != "silu"
        or mixer.conv_kernel_size < 2
        or mixer.in_proj.bias is not None
        or mixer.time_step_limit is None
        or tuple(mixer.time_step_limit) != (0.0, float("inf"))
    ):
        raise SpyreUnsupportedModelError(
            "Mamba-2 requires one group, stick-aligned head and state dimensions, "
            "SiLU, a causal convolution, bias-free projections and unrestricted dt"
        )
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
    mixer._spyre_step = torch.compile(_token_step, dynamic=False, fullgraph=True)


def run_scan(mixer, projected, mask, history, state, selectors):
    output = torch.zeros(
        *projected.shape[:2],
        mixer.intermediate_size,
        dtype=projected.dtype,
        device=projected.device,
    )
    for selector in selectors:
        output, history, state = mixer._spyre_step(
            projected, mask, selector, output, history, state, *mixer._spyre_constants
        )
    return output, history, state
