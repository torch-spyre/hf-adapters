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

"""Spyre-form Mamba2 mixer (Nemotron-H layout): chunked prefill and one-token decode.

The math is the Hugging Face ``NemotronHMamba2Mixer`` torch path (batch 1). Each
form below is a device constraint, not a style choice:

* Head dim padded to whole 64-element sticks (e.g. 80 -> 128) with zero weights.
  A head-batched ``bmm`` on 80-wide heads fails with
  ``Unexpected stick expression Mod(80*d0 + d2, 64)``.
* The causal depthwise conv is one matmul with a host-built shift matrix; shifted
  slices along time fail with ``no mechanism to resolve stick incompatibility``.
  The same goes for masks built on the device, so every mask and selector is an input.
* Every SSD exponent is a sum of same-sign terms (a masked matmul or a plain
  ``cumsum``), never a difference of two prefix sums. With ``|A * dt|`` up to ~400
  per token, a chunk's prefix sum reaches ~1.5e4. The device fp16 ``cumsum`` and
  ``sum`` then differ by more than the true gap, so ``exp(sum - cumsum)`` (true
  value <= 1) came out at 54.6 and the multi-chunk state went to NaN.

State layouts: the conv state is ``[1, K-1, C]`` (the last ``K-1`` conv inputs,
oldest first) and the SSM state is ``[H, N, P2]`` (``P2`` = padded head dim).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

Tensors = dict[str, torch.Tensor]
State = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

STICK = 64


@dataclass(frozen=True)
class Mamba2Shape:
    hidden: int
    heads: int
    head_dim: int
    state: int
    groups: int
    kernel: int
    chunk: int
    eps: float
    dt_min: float

    @classmethod
    def from_config(cls, config: Any) -> Mamba2Shape:
        shape = cls(
            config.hidden_size,
            config.mamba_num_heads,
            config.mamba_head_dim,
            config.ssm_state_size,
            config.n_groups,
            config.conv_kernel,
            config.chunk_size,
            config.layer_norm_epsilon,
            config.time_step_min,
        )
        if shape.heads % shape.groups:
            raise ValueError(
                f"mamba_num_heads {shape.heads} is not a multiple of n_groups {shape.groups}"
            )
        return shape

    @property
    def padded_head_dim(self) -> int:
        return STICK * math.ceil(self.head_dim / STICK)

    @property
    def inner(self) -> int:  # padded heads * head dim
        return self.heads * self.padded_head_dim

    @property
    def conv_dim(self) -> int:
        return self.inner + 2 * self.groups * self.state


def prepare_weights(
    mixer: torch.nn.Module, shape: Mamba2Shape
) -> dict[str, torch.Tensor]:
    """The mixer's weights with every per-head slice zero-padded to ``padded_head_dim``."""
    H, P, P2 = shape.heads, shape.head_dim, shape.padded_head_dim
    din = H * P

    def heads(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        s = list(t.shape)
        s[dim : dim + 1] = [H, P]
        t = t.reshape(s)
        pad = [0, 0] * (t.dim() - dim - 2) + [0, P2 - P]
        return F.pad(t, pad).reshape(*s[:dim], H * P2, *s[dim + 2 :])

    w = {k: v.detach().float() for k, v in mixer.state_dict().items()}
    ip = w["in_proj.weight"]
    gate, xbc, dt = (
        ip[:din],
        ip[din : din + din + 2 * shape.groups * shape.state],
        ip[2 * din + 2 * shape.groups * shape.state :],
    )
    cw, cb = w["conv1d.weight"][:, 0, :], w["conv1d.bias"]  # [C, K], [C]
    return {
        "in_proj": torch.cat([heads(gate), heads(xbc[:din]), xbc[din:], dt])
        .t()
        .contiguous(),
        "conv_w": torch.cat([heads(cw[:din]), cw[din:]]).t().contiguous(),  # [K, C]
        "conv_b": torch.cat([heads(cb[:din]), cb[din:]]),
        "norm_w": heads(w["norm.weight"]),
        "out_proj": heads(w["out_proj.weight"], dim=1).t().contiguous(),
        "A": -torch.exp(w["A_log"]),
        "D": w["D"],
        "dt_bias": w["dt_bias"],
        # Decode-only constants: per-head scalars expanded into x's flat layout by an exact
        # one-hot matmul, and the identity that turns a row into a column.
        "head_expand": torch.repeat_interleave(torch.eye(H), P2, dim=1),  # [H, H * P2]
        "D_expand": torch.repeat_interleave(w["D"], P2),
        "eye_n": torch.eye(shape.state),
    }


def prefill_inputs(length: int, shape: Mamba2Shape) -> dict[str, torch.Tensor]:
    """Host-built constants for a prefill of ``length`` real tokens, right-padded to whole chunks."""
    K, CH = shape.kernel, shape.chunk
    T = CH * math.ceil(length / CH)
    shifts = torch.stack(
        [torch.diag(torch.ones(T - s), -s) for s in range(K - 1, -1, -1)]
    )  # [K, T, T]
    tril = torch.tril(torch.ones(CH, CH))
    select = torch.zeros(
        K - 1, T
    )  # the last K-1 real inputs, oldest first; rows before t=0 stay zero
    for r in range(K - 1):
        t = length - (K - 1) + r
        if t >= 0:
            select[r, t] = 1.0
    return {
        "shifts": shifts.reshape(K * T, T),
        "tril": tril,
        "strict": tril - torch.eye(CH),
        "valid": (torch.arange(T) < length).float()[:, None],  # [T, 1]
        "select": select,
    }


def _split(z: torch.Tensor, shape: Mamba2Shape) -> State:
    d, c = shape.inner, shape.conv_dim
    return z[..., :d], z[..., d : d + c], z[..., d + c :]


def _heads_bc(
    t: torch.Tensor, shape: Mamba2Shape
) -> torch.Tensor:  # [T, G*N] -> [H, T, N]
    G, N, H = shape.groups, shape.state, shape.heads
    T = t.shape[0]
    return (
        t.view(T, G, 1, N)
        .expand(T, G, H // G, N)
        .reshape(T, H, N)
        .permute(1, 0, 2)
        .contiguous()
    )


def _out(
    w: Tensors, y: torch.Tensor, gate: torch.Tensor, shape: Mamba2Shape
) -> torch.Tensor:
    """Gated group RMSNorm and out_proj; the pad columns are zeros, so the mean uses the real width."""
    y = y * F.silu(gate)
    g = y.view(*y.shape[:-1], shape.groups, shape.inner // shape.groups)
    g = g * torch.rsqrt(
        g.pow(2).sum(-1, keepdim=True) / (shape.heads * shape.head_dim // shape.groups)
        + shape.eps
    )
    return (w["norm_w"] * g.reshape(y.shape)) @ w["out_proj"]


def prefill(w: Tensors, h: torch.Tensor, c: Tensors, shape: Mamba2Shape) -> State:
    """``h`` [1, T, hidden] (T = whole chunks, real tokens first) -> (out, conv_state, ssm_state)."""
    H, N, P2, K, CH = (
        shape.heads,
        shape.state,
        shape.padded_head_dim,
        shape.kernel,
        shape.chunk,
    )
    T = h.shape[1]
    gate, xbc_in, dt = _split(h @ w["in_proj"], shape)
    conv_state = (c["select"] @ xbc_in[0])[None]
    sh = (c["shifts"] @ xbc_in[0]).view(K, T, -1)
    xbc = F.silu((sh * w["conv_w"][:, None, :]).sum(0) + w["conv_b"])
    x, B, C = (
        xbc[:, : shape.inner],
        xbc[:, shape.inner : shape.inner + shape.groups * N],
        xbc[:, shape.inner + shape.groups * N :],
    )
    dt = (
        torch.clamp(F.softplus(dt[0] + w["dt_bias"]), min=shape.dt_min) * c["valid"]
    )  # pad rows: no decay, no input
    xh = x.view(T, H, P2).permute(1, 0, 2).contiguous()
    Bh, Ch = _heads_bc(B, shape), _heads_bc(C, shape)
    dth = dt.t().contiguous()  # [H, T]
    Ad = w["A"][:, None] * dth
    xd = xh * dth[..., None]
    S = torch.zeros(H, N, P2, dtype=h.dtype, device=h.device)
    ys = []
    for i in range(T // CH):
        sl = slice(i * CH, (i + 1) * CH)
        xc, Bc, Cc, a = xd[:, sl], Bh[:, sl], Ch[:, sl], Ad[:, sl]
        acs = torch.cumsum(a, dim=-1)  # sum_{k<=l} a[k]
        rest = a @ c["strict"]  # sum_{k>l} a[k]
        seg = torch.matmul(
            c["tril"], a[:, :, None] * c["strict"]
        )  # [H, i, j] = sum_{j<k<=i} a[k]
        y = torch.bmm(
            torch.bmm(Cc, Bc.transpose(1, 2)) * (torch.exp(seg) * c["tril"]), xc
        )
        y = y + torch.bmm(Cc, S) * torch.exp(acs)[..., None]
        S = S * torch.exp(a.sum(-1, keepdim=True))[..., None] + torch.bmm(
            (Bc * torch.exp(rest)[..., None]).transpose(1, 2), xc
        )
        ys.append(y)
    y = torch.cat(ys, dim=1) + w["D"][:, None, None] * xh
    return (
        _out(w, y.permute(1, 0, 2).reshape(1, T, shape.inner), gate, shape),
        conv_state,
        S,
    )


def decode(
    w: Tensors,
    h: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    shape: Mamba2Shape,
) -> State:
    """One token: ``h`` [1, 1, hidden] -> (out [1, 1, hidden], conv_state, ssm_state)."""
    H, N, P2 = shape.heads, shape.state, shape.padded_head_dim
    gate, xbc, dt = _split(h @ w["in_proj"], shape)
    win = torch.cat([conv_state, xbc], dim=1)  # [1, K, C]
    xbc = F.silu((win * w["conv_w"]).sum(1, keepdim=True) + w["conv_b"])[0]
    x, B, C = (
        xbc[:, : shape.inner],
        xbc[:, shape.inner : shape.inner + shape.groups * N],
        xbc[:, shape.inner + shape.groups * N :],
    )
    dt = torch.clamp(F.softplus(dt[0] + w["dt_bias"]), min=shape.dt_min)  # [1, H]
    # A [H]-stick tensor must not meet a [P2]-stick one in a pointwise op: expand dt into x's layout.
    xd = x * (dt @ w["head_expand"])
    decay = torch.exp((dt * w["A"]) @ w["head_expand"]).view(H, 1, P2)
    Bh, Ch = _heads_bc(B, shape), _heads_bc(C, shape)  # [H, 1, N]
    # B as a column: a K=1 bmm lowers to a pointwise outer product whose N-stick input cannot be restickified.
    s = ssm_state * decay + (w["eye_n"] * Bh).sum(-1, keepdim=True) * xd.view(H, 1, P2)
    y = torch.bmm(Ch, s).reshape(1, shape.inner) + w["D_expand"] * x
    return _out(w, y.reshape(1, 1, shape.inner), gate, shape), win[:, 1:], s
