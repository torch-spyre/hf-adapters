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

"""Shared Qwen3.5/Qwen4 attention, MoE routing and Gated DeltaNet helpers.

Attention: the doubled ``[query, gate]`` q_proj is split into two projections
and RoPE-permuted for partial rotary dimensions.

MoE: routing runs exactly on CPU (fp32 softmax, normalized top-k); routed
experts, the sigmoid-gated shared expert and the TP all-reduce run on Spyre.

Gated DeltaNet: a Spyre-resident core. Ported from sglang-spyre's
``gdn_device`` (the forms it runs on the card for decode, tree verify and
prefill), adapted to the Hugging Face Qwen3.5 projection layout. The causal
convolution, gates, q/k L2 norm, delta rule and gated RMSNorm run as compiled
Spyre graphs shared by every layer: the per-layer values are tensor inputs and
the head counts trace-time constants. A decode token takes one call of the
token graph. A prefill chunk takes one call of the chunk graph per
:data:`GDN_CHUNK_ROWS` rows: the rows' projections are picked in-graph by
one-hot matmuls and their outputs land in their rows of an accumulator, so no
eager view of a card tensor enters or leaves the graph.

Each DeltaNet form below is a device constraint, not a style choice:

* No fp32 matmul. The only matmul is an exact one-hot copy of the gate inputs
  into per-head rows.
* Every tensor keeps whole 64-element sticks on its last dimension. A row
  vector becomes a column with ``(eye * row).sum(-1, keepdim)`` and back with
  ``(col * eye).sum(-2)``, both exact.
* fp16-only graph boundary: an in-graph fp16 -> fp32 cast yields an fp32
  element arrangement that cannot be mixed with an fp32 graph input, so the
  fp32 state and constants cross as fp16 ``(hi, lo)`` pairs
  (``x = hi + lo / 1024``, about 20 significant bits).
* Spyre's fp32 ``exp`` has about 11 bits, so ``exp`` is Newton-refined against
  the fp32-accurate ``log``, and the decay near 1 uses a Taylor ``1 + expm1``
  so long-memory heads do not drift. ``softplus`` is rebuilt from
  ``relu`` / ``abs`` / ``exp`` / ``log``.

State layouts: the convolution state is ``[B, K-1, C]`` (oldest token first,
``C`` on the stick), and the recurrent state ``[2 * B * HV, Dv, Dk]`` fp16 holds
the ``hi`` rows followed by the ``lo`` rows of the fp32 ``[B, HV, Dv, Dk]``
state.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters.hf_common import (
    MOE_TILE,
    moe_decode_selected_experts,
    moe_prefill_all_experts,
    permute_proj_for_rope,
)
from hf_adapters.hf_common import (
    SPYRE_TP_CPU_STAGED_MODULES as SPYRE_TP_CPU_STAGED_MODULES,
)
from hf_adapters.spyre_tensor_parallel import spyre_compiled_all_reduce

STICK = 64
HILO_SCALE = 1024.0
L2NORM_EPS = 1e-6
# exp(-20) = 2e-9 stands in for anything smaller, so log never sees 0.
EXP_CLAMP = 20.0

# ---------------------------------------------------------------------------
# Device-accurate elementwise numerics
# ---------------------------------------------------------------------------


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + L2NORM_EPS)


def _exp(x: torch.Tensor) -> torch.Tensor:
    """fp32-accurate ``exp`` from the card's ``exp`` and ``log``."""
    x = torch.clamp(x, -EXP_CLAMP, EXP_CLAMP)
    e0 = torch.exp(x)
    return e0 * (1.0 + (x - torch.log(e0)))


def _exp_nonpos(x: torch.Tensor) -> torch.Tensor:
    """``exp(x)`` for ``x <= 0`` with an error relative to ``1 - exp(x)``."""
    t = 1.0 + x / 9.0
    for n in (8, 7, 6, 5, 4, 3, 2):
        t = 1.0 + (x / float(n)) * t
    near = 1.0 + x * t
    return torch.where(x > -0.5, near, _exp(x))


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + _exp(-x))


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * _sigmoid(x)


def _softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) + torch.log(1.0 + _exp(-torch.abs(x)))


def _rms_norm(x: torch.Tensor, norm: Any) -> torch.Tensor:
    """Qwen3.5/Qwen4 RMSNorm, avoiding ``pow`` in compiled Spyre regions."""
    weight: torch.Tensor = norm.weight
    epsilon: float = norm.eps
    input_dtype = x.dtype
    x_float = x.float()
    x_float = x_float * torch.rsqrt(
        (x_float * x_float).mean(-1, keepdim=True) + epsilon
    )
    return (x_float * (1.0 + weight.float())).to(input_dtype)


# ---------------------------------------------------------------------------
# fp16 (hi, lo) transport of fp32 values
# ---------------------------------------------------------------------------


def split_hilo(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Host split of fp32 ``x`` into fp16 ``(hi, lo)`` with ``x ~= hi + lo / 1024``."""
    x = x.float()
    hi = x.half().float()
    lo = ((x - hi) * HILO_SCALE).half()
    return hi.half(), lo


def join_hilo(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    return hi.to(torch.float32) + lo.to(torch.float32) * (1.0 / HILO_SCALE)


def _split_in_graph(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hi = x.to(torch.float16)
    lo = ((x - hi.to(x.dtype)) * HILO_SCALE).to(torch.float16)
    return hi, lo


# ---------------------------------------------------------------------------
# Gated attention projections
# ---------------------------------------------------------------------------


def _split_gated_q_projection(
    attn: Any, num_heads: int, head_dim: int
) -> tuple[nn.Linear, nn.Linear]:
    """Split per-head ``[query, gate]`` rows from the doubled Qwen q_proj."""
    source: nn.Linear = attn.q_proj
    hidden_size = source.weight.shape[1]
    source_weight = source.weight.detach().to("cpu")
    weights = source_weight.view(num_heads, 2, head_dim, hidden_size)

    query = nn.Linear(hidden_size, num_heads * head_dim, bias=source.bias is not None)
    gate = nn.Linear(hidden_size, num_heads * head_dim, bias=source.bias is not None)
    query.weight = nn.Parameter(
        weights[:, 0].contiguous().view(-1, hidden_size), requires_grad=False
    )
    gate.weight = nn.Parameter(
        weights[:, 1].contiguous().view(-1, hidden_size), requires_grad=False
    )
    if source.bias is not None:
        biases = source.bias.detach().to("cpu").view(num_heads, 2, head_dim)
        query.bias = nn.Parameter(
            biases[:, 0].contiguous().view(-1), requires_grad=False
        )
        gate.bias = nn.Parameter(
            biases[:, 1].contiguous().view(-1), requires_grad=False
        )
    return query, gate


def _prepare_attention_projections(
    model: Any,
    layer: Any,
    head_dim: int,
    rope_permutation: torch.Tensor | None,
) -> tuple[nn.Linear, nn.Linear]:
    """Split and RoPE-permute one Qwen gated attention projection."""
    local_query_heads = layer.self_attn.q_proj.weight.shape[0] // (2 * head_dim)
    local_kv_heads = layer.self_attn.k_proj.weight.shape[0] // head_dim
    query_projection, gate_projection = _split_gated_q_projection(
        layer.self_attn, local_query_heads, head_dim
    )
    # The split projections contain all original rows; do not carry the doubled
    # source parameter onto the accelerator as a third copy.
    layer.self_attn.q_proj = nn.Identity()
    if rope_permutation is not None:
        permute_proj_for_rope(
            query_projection, local_query_heads, head_dim, rope_permutation
        )
        permute_proj_for_rope(
            layer.self_attn.k_proj, local_kv_heads, head_dim, rope_permutation
        )
        q_norm_device = layer.self_attn.q_norm.weight.device
        k_norm_device = layer.self_attn.k_norm.weight.device
        layer.self_attn.q_norm.weight.data = (
            layer.self_attn.q_norm.weight.data.to("cpu")[rope_permutation]
            .contiguous()
            .to(q_norm_device)
        )
        layer.self_attn.k_norm.weight.data = (
            layer.self_attn.k_norm.weight.data.to("cpu")[rope_permutation]
            .contiguous()
            .to(k_norm_device)
        )
    model._spyre_q_projs.append(query_projection)
    model._spyre_gate_projs.append(gate_projection)
    return query_projection, gate_projection


# ---------------------------------------------------------------------------
# MoE routing and experts
# ---------------------------------------------------------------------------


def _router_topk_cpu(
    x: torch.Tensor, router_weight: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the stock Qwen router exactly on CPU.

    Routing is deliberately a graph boundary. Besides preserving HF's fp32
    softmax, this avoids the keep_by_index -> packed-BMM layout permutation in
    current torch-spyre builds.
    """
    if x.device.type != "cpu" or router_weight.device.type != "cpu":
        raise RuntimeError("Qwen MoE routing must be CPU staged")
    router_logits = F.linear(x, router_weight)
    probabilities = torch.softmax(router_logits, dtype=torch.float32, dim=-1)
    weights, expert_indices = torch.topk(probabilities, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(x.dtype), expert_indices


def _route_decode_on_cpu(
    x: torch.Tensor, mlp: Any, top_k: int, stick_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    weights, expert_indices = _router_topk_cpu(x.to("cpu"), mlp.gate.weight, top_k)
    weights = weights[..., None].expand(-1, -1, stick_size).contiguous()
    return weights.to(x.device), expert_indices.to(x.device)


def _moe_prefill_routing(x: torch.Tensor, mlp: Any, top_k: int) -> torch.Tensor:
    weights, selected = _router_topk_cpu(x.to("cpu"), mlp.gate.weight, top_k)
    routing = torch.zeros(
        x.shape[0], mlp.gate.weight.shape[0], dtype=x.dtype, device="cpu"
    ).scatter(-1, selected, weights)
    return routing.to(x.device)


def _moe_decode(
    x: torch.Tensor,
    mlp: Any,
    weights: torch.Tensor,
    expert_indices: torch.Tensor,
    top_k: int,
    stick_size: int,
) -> torch.Tensor:
    experts: Any = mlp.experts
    output: torch.Tensor = moe_decode_selected_experts(
        x,
        weights[..., 0],
        expert_indices,
        experts.gate_proj,
        experts.up_proj,
        experts.down_proj,
        top_k,
        MOE_TILE,
        stick_size,
        "silu",
    )

    return output


def _decode_routed_experts(
    x: torch.Tensor,
    weights: torch.Tensor,
    expert_indices: torch.Tensor,
    mlp: Any,
    top_k: int,
    stick_size: int,
) -> torch.Tensor:
    return _moe_decode(x, mlp, weights, expert_indices, top_k, stick_size)


def _prefill_routed_experts(
    x: torch.Tensor, routing_weight: torch.Tensor, mlp: Any
) -> torch.Tensor:
    experts: Any = mlp.experts
    output: torch.Tensor = moe_prefill_all_experts(
        x,
        routing_weight[..., None],
        experts.gate_proj,
        experts.up_proj,
        experts.down_proj,
        "silu",
    )
    return output


def _reduce_expert_output_fp32(
    output: torch.Tensor, tp_group_name: str | None
) -> torch.Tensor:
    """Reduce a materialized routed-expert output through an FP32 graph."""
    if tp_group_name is None:
        return output
    output_dtype = output.dtype
    return spyre_compiled_all_reduce(output.float(), tp_group_name).to(output_dtype)


def _shared_expert(x: torch.Tensor, mlp: Any) -> torch.Tensor:
    shared: Any = mlp.shared_expert
    output: torch.Tensor = shared.down_proj(
        F.silu(shared.gate_proj(x)) * shared.up_proj(x)
    )
    return torch.sigmoid(mlp.shared_expert_gate(x)) * output


# ---------------------------------------------------------------------------
# Gated DeltaNet: layouts and per-layer constants
# ---------------------------------------------------------------------------


def core_dtype(dtype: torch.dtype) -> torch.dtype:
    """The core's activation dtype for a model of ``dtype``.

    16-bit models run the core in fp16, the form whose fp16 ``(hi, lo)`` state
    boundary is proven on the card: values cast in-graph from bf16 and from fp16
    do not share an fp32 element arrangement. fp32 (CPU references) is kept.
    """
    return torch.float32 if dtype == torch.float32 else torch.float16


def ba_layout(num_v_heads: int) -> tuple[int, int]:
    """``(width, a_offset)`` of the stick-padded ``[b | 0 | a | 0]`` projection."""
    half = STICK // 2 * math.ceil(num_v_heads / (STICK // 2))
    return 2 * half, half


def pad_ba_weight(b_weight: torch.Tensor, a_weight: torch.Tensor) -> torch.Tensor:
    """``in_proj_b`` / ``in_proj_a`` rows -> one stick-padded ``[b | 0 | a | 0]`` weight."""
    num_v_heads = b_weight.shape[0]
    width, offset = ba_layout(num_v_heads)
    weight = b_weight.new_zeros((width, b_weight.shape[1]))
    weight[:num_v_heads] = b_weight
    weight[offset : offset + num_v_heads] = a_weight
    return weight


def gate_expand_matrix(
    num_v_heads: int, head_k_dim: int, head_v_dim: int
) -> torch.Tensor:
    """One-hot ``[BA, HV*Dk + HV*Dv]`` copying ``a`` to ``Dk`` and ``b`` to ``Dv`` lanes."""
    width, offset = ba_layout(num_v_heads)
    expand = torch.zeros(width, num_v_heads * (head_k_dim + head_v_dim))
    base = num_v_heads * head_k_dim
    for head in range(num_v_heads):
        expand[offset + head, head * head_k_dim : (head + 1) * head_k_dim] = 1
        expand[head, base + head * head_v_dim : base + (head + 1) * head_v_dim] = 1
    return expand.half()


class GDNStaticParameters(TypedDict):
    hk: int
    hv: int
    dk: int
    dv: int
    norm_eps: float
    gate_activation: str
    round_native_activations: bool


@dataclass
class GDNSpyreConstants:
    """Per-layer device constants and static sizes of :func:`gdn_token_graph`."""

    tensors: tuple[torch.Tensor, ...]
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    kernel_size: int
    norm_eps: float
    gate_activation: str = "silu"
    round_native_activations: bool = False

    @property
    def conv_dim(self: GDNSpyreConstants) -> int:
        return (
            2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim
        )

    @property
    def value_dim(self: GDNSpyreConstants) -> int:
        return self.num_v_heads * self.head_v_dim

    def static(self: GDNSpyreConstants) -> GDNStaticParameters:
        return dict(
            hk=self.num_k_heads,
            hv=self.num_v_heads,
            dk=self.head_k_dim,
            dv=self.head_v_dim,
            norm_eps=self.norm_eps,
            gate_activation=self.gate_activation,
            round_native_activations=self.round_native_activations,
        )


def prepare_gdn_constants(
    linear_attn: Any, device: str | torch.device
) -> GDNSpyreConstants:
    """Build the fp16 ``(hi, lo)`` constants of one HF Qwen DeltaNet layer on ``device``."""
    num_k_heads: int = linear_attn.num_k_heads
    num_v_heads: int = linear_attn.num_v_heads
    head_k_dim: int = linear_attn.head_k_dim
    head_v_dim: int = linear_attn.head_v_dim
    conv_weight = linear_attn.conv1d.weight.detach().to("cpu", torch.float32)
    taps = conv_weight[:, 0, :].t().contiguous()  # [K, C]
    neg_a = -linear_attn.A_log.detach().to("cpu", torch.float32).exp()
    dt_bias = linear_attn.dt_bias.detach().to("cpu", torch.float32)
    per_head = (num_v_heads, 1, head_k_dim)
    tensors = (
        *split_hilo(taps),
        gate_expand_matrix(num_v_heads, head_k_dim, head_v_dim),
        *split_hilo(neg_a.reshape(num_v_heads, 1, 1).expand(per_head).contiguous()),
        *split_hilo(dt_bias.reshape(num_v_heads, 1, 1).expand(per_head).contiguous()),
        torch.eye(head_v_dim, dtype=torch.float16),
        *split_hilo(linear_attn.norm.weight.detach().to("cpu", torch.float32)),
    )
    return GDNSpyreConstants(
        tensors=tuple(t.contiguous().to(device) for t in tensors),
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        kernel_size=linear_attn.conv_kernel_size,
        norm_eps=float(linear_attn.norm.variance_epsilon),
    )


def token_selectors(
    sequence_length: int, dtype: torch.dtype, device: str | torch.device
) -> tuple[torch.Tensor, ...]:
    """The ``[1, T, 1]`` one-hot row selectors of a ``T``-token chunk, on ``device``."""
    eye = torch.eye(sequence_length, dtype=dtype)
    return tuple(
        eye[index].reshape(1, sequence_length, 1).contiguous().to(device)
        for index in range(sequence_length)
    )


# ---------------------------------------------------------------------------
# Gated DeltaNet: one-token step and its compiled Spyre graph
# ---------------------------------------------------------------------------


def _gdn_conv_activation(
    acc: torch.Tensor, act_dtype: torch.dtype, round_native_activations: bool
) -> torch.Tensor:
    """SiLU of the fp32 convolution sum, rounded like the stock layers if asked."""
    # Stock convolution and SiLU each return the model activation dtype.
    # Qwen4's sparse indexer can amplify skipping either rounding boundary.
    f32 = torch.float32
    if round_native_activations:
        return _silu(acc.to(act_dtype).to(f32)).to(act_dtype).to(f32)
    return _silu(acc)


def _gdn_heads(
    act: torch.Tensor, *, hk: int, hv: int, dk: int, dv: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[N, C]`` activations -> L2-normed, scaled and repeated ``q``, ``k`` and ``v``."""
    rows = act.shape[0]
    key_dim = hk * dk
    q = _l2norm(act[:, :key_dim].reshape(rows, hk, dk))
    k = _l2norm(act[:, key_dim : 2 * key_dim].reshape(rows, hk, dk))
    v = act[:, 2 * key_dim :].reshape(rows, hv, dv)
    # Scale before expanding heads: applying the FP32 scalar after the expanded
    # view corrupts repeated query lanes in Spyre's element arrangement.
    q = q * (dk**-0.5)
    if hv != hk:
        repeats = hv // hk
        q = torch.repeat_interleave(q, repeats, dim=1)
        k = torch.repeat_interleave(k, repeats, dim=1)
    return q, k, v


def _gdn_gates(
    ba: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a: torch.Tensor,
    dt_bias: torch.Tensor,
    act_dtype: torch.dtype,
    *,
    hv: int,
    dk: int,
    dv: int,
    round_native_activations: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head ``(decay, beta)`` scalars ``[N, HV, 1, 1]`` of ``N`` gate rows."""
    f32 = torch.float32
    gates = torch.matmul(ba, gate_expand.to(ba.dtype)).to(f32)  # exact one-hot copy
    a_rep = gates[:, : hv * dk].reshape(-1, hv, 1, dk)
    b_rep = gates[:, hv * dk :].reshape(-1, hv, 1, dv)
    # The gate inputs are replicated across each head's lanes; an exact amax
    # over the lanes yields one [N, HV, 1, 1] scalar per head. It broadcasts at
    # the stick, so it combines with operands of either element arrangement
    # (torch-spyre gives the gate path a standard one and the state, cast from
    # fp16, a staggered one).
    decay = _exp_nonpos(neg_a * _softplus(a_rep + dt_bias)).amax(-1, keepdim=True)
    beta: torch.Tensor = _sigmoid(b_rep)
    if round_native_activations:
        beta = beta.to(act_dtype).to(f32)
    return decay, beta.amax(-1, keepdim=True)


def _gdn_gated_norm(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    act_dtype: torch.dtype,
    *,
    norm_eps: float,
    gate_activation: str,
    round_native_activations: bool,
) -> torch.Tensor:
    """Gated RMSNorm of the ``[N, HV, Dv]`` core output, in ``act_dtype``."""
    f32 = torch.float32
    xf: torch.Tensor = core.to(act_dtype).to(f32)
    xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + norm_eps)
    # Qwen3.5 uses SiLU; Qwen4 checkpoints can use a sigmoid output gate.
    gate: torch.Tensor = (
        _sigmoid(z.to(f32)) if gate_activation == "sigmoid" else _silu(z.to(f32))
    )
    weighted: torch.Tensor = (
        (norm_weight.to(act_dtype) * xf.to(act_dtype)).to(f32)
        if round_native_activations
        else norm_weight * xf.to(act_dtype).to(f32)
    )
    return (weighted * gate).to(act_dtype)


def gdn_token_step(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    taps: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a: torch.Tensor,
    dt_bias: torch.Tensor,
    eye_v: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    norm_eps: float,
    gate_activation: str = "silu",
    round_native_activations: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One token of convolution, gates, L2 norm, delta rule and gated norm.

    Args:
        qkvz: ``[B, 2*HK*Dk + 2*HV*Dv]`` projection of the token (``q|k|v|z``).
        ba: ``[B, BA]`` padded ``[b | 0 | a | 0]`` gate projection.
        conv_state: ``[B, K-1, C]``, oldest token first.
        ssm_state: ``[B, HV, Dv, Dk]`` fp32.
        taps: ``[K, C]`` fp32; ``taps[K-1]`` multiplies the current token.
        gate_expand: one-hot ``[BA, HV*Dk + HV*Dv]``.
        neg_a: ``[HV, 1, Dk]`` fp32 ``-exp(A_log)`` per head.
        dt_bias: ``[HV, 1, Dk]`` fp32.
        eye_v: ``[Dv, Dv]`` identity.
        norm_weight: ``[Dv]`` fp32 gated-RMSNorm weight.

    Returns:
        ``(y [B, HV*Dv], new_conv [B, K-1, C], new_ssm [B, HV, Dv, Dk] fp32)``.
    """
    f32 = torch.float32
    act_dtype = qkvz.dtype
    batch_size = qkvz.shape[0]
    conv_dim = 2 * hk * dk + hv * dv
    history = conv_state.shape[1]
    x_raw = qkvz[:, :conv_dim]
    z = qkvz[:, conv_dim:].reshape(batch_size, hv, dv)

    # Depthwise causal convolution, current token first.
    state = conv_state.to(f32)
    acc = x_raw.to(f32) * taps[history]
    for lag in range(1, history + 1):
        acc = acc + state[:, history - lag] * taps[history - lag]
    act = _gdn_conv_activation(acc, act_dtype, round_native_activations)
    new_conv = torch.cat(
        [conv_state[:, 1:], x_raw.unsqueeze(1).to(conv_state.dtype)], dim=1
    )

    q, k, v = _gdn_heads(act, hk=hk, hv=hv, dk=dk, dv=dv)
    decay, beta = _gdn_gates(
        ba,
        gate_expand,
        neg_a,
        dt_bias,
        act_dtype,
        hv=hv,
        dk=dk,
        dv=dv,
        round_native_activations=round_native_activations,
    )
    eye = eye_v.to(f32)

    h = ssm_state * decay  # [B, HV, Dv, Dk] * [B, HV, 1, 1]
    k_row = k.unsqueeze(2)
    kv = (h * k_row).sum(-1, keepdim=True)  # [B, HV, Dv, 1]
    v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)
    h = h + (v_col - kv) * beta * k_row
    core = ((h * q.unsqueeze(2)).sum(-1, keepdim=True) * eye).sum(-2)  # [B, HV, Dv]

    y = _gdn_gated_norm(
        core,
        z,
        norm_weight,
        act_dtype,
        norm_eps=norm_eps,
        gate_activation=gate_activation,
        round_native_activations=round_native_activations,
    )
    return y.reshape(batch_size, hv * dv), new_conv, h


def gdn_token_graph(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    selector: torch.Tensor,
    y_acc: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    taps_hi: torch.Tensor,
    taps_lo: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a_hi: torch.Tensor,
    neg_a_lo: torch.Tensor,
    dt_bias_hi: torch.Tensor,
    dt_bias_lo: torch.Tensor,
    eye_v: torch.Tensor,
    norm_hi: torch.Tensor,
    norm_lo: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    norm_eps: float,
    gate_activation: str = "silu",
    round_native_activations: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The Spyre graph: one token of a ``[B, T, W]`` chunk, fp16 state boundary.

    ``selector`` is a ``[1, T, 1]`` one-hot of the token's row (an exact masked
    sum picks the row); ``y_acc`` ``[B, T, HV*Dv]`` carries the rows done so far
    and receives this token's output. Returns ``(y_acc, conv_state, ssm_state)``.
    """
    batch_size = qkvz.shape[0]
    x = (qkvz * selector).sum(1)
    b = (ba * selector).sum(1)
    hilo = ssm_state.reshape(2, batch_size, hv, dv, dk)
    y, new_conv, h = gdn_token_step(
        x,
        b,
        conv_state,
        join_hilo(hilo[0], hilo[1]),
        join_hilo(taps_hi, taps_lo),
        gate_expand,
        join_hilo(neg_a_hi, neg_a_lo),
        join_hilo(dt_bias_hi, dt_bias_lo),
        eye_v,
        join_hilo(norm_hi, norm_lo),
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        norm_eps=norm_eps,
        gate_activation=gate_activation,
        round_native_activations=round_native_activations,
    )
    hi, lo = _split_in_graph(h)
    new_ssm = torch.cat([hi, lo], dim=0).reshape(2 * batch_size * hv, dv, dk)
    return y_acc + selector * y.unsqueeze(1), new_conv, new_ssm


# ---------------------------------------------------------------------------
# Gated DeltaNet: a block of prefill rows per compiled Spyre graph
# ---------------------------------------------------------------------------

# Prefill rows per :func:`gdn_chunk_graph` call: sglang-spyre's card-proven
# ``SPYRE_GDN_PREFILL_K`` default.
GDN_CHUNK_ROWS = 16


@dataclass
class GDNChunkPlan:
    """One-hot constants of the ``K``-row blocks of a ``T``-row prefill chunk.

    Per block starting at row ``s`` with ``n <= K`` valid rows:

    * ``select`` ``[K, T]`` picks rows ``s .. s+n-1`` (one-hot matmul, rows past
      ``n`` all zero) and ``place`` ``[K, T, 1]`` holds the same picks as columns
      that put each output row back into its chunk row;
    * ``lags`` ``[(W-1)*K, W-1+K]`` reads the convolution lags of every row from
      ``[conv_state | rows]`` (``W`` the kernel size) and ``history``
      ``[W-1, W-1+K]`` the newest ``W-1`` of them, the next convolution state;
    * ``valid`` ``[K, 1, 1, 1]`` is 1 on valid rows; a padding row decays by 1
      and updates nothing;
    * ``row_eye`` ``[K, K, 1, 1, 1]`` holds row ``i``'s one-hot column, which
      accumulates its core output.
    """

    blocks: tuple[tuple[torch.Tensor, ...], ...]


def gdn_chunk_plan(
    sequence_length: int,
    kernel_size: int,
    dtype: torch.dtype,
    device: str | torch.device,
    rows: int = GDN_CHUNK_ROWS,
) -> GDNChunkPlan:
    """Build the :class:`GDNChunkPlan` of a ``sequence_length``-row chunk on ``device``."""
    rows = min(rows, sequence_length)
    history = kernel_size - 1
    extended = history + rows
    row_eye = torch.eye(rows, dtype=dtype).reshape(rows, rows, 1, 1, 1)
    blocks = []
    for start in range(0, sequence_length, rows):
        count = min(rows, sequence_length - start)
        select = torch.zeros(rows, sequence_length, dtype=dtype)
        select[torch.arange(count), start + torch.arange(count)] = 1
        # Lag ``L`` of row ``i`` is row ``i - L``, else conv-state row ``W-1-(L-i)``.
        lags = torch.zeros(history * rows, extended, dtype=dtype)
        for row in range(rows):
            for lag in range(1, history + 1):
                lags[(lag - 1) * rows + row, history + row - lag] = 1
        newest = torch.zeros(history, extended, dtype=dtype)
        newest[torch.arange(history), count + torch.arange(history)] = 1
        valid = torch.zeros(rows, 1, 1, 1, dtype=dtype)
        valid[:count] = 1
        blocks.append(
            tuple(
                t.contiguous().to(device)
                for t in (select, select.unsqueeze(-1), lags, newest, valid, row_eye)
            )
        )
    return GDNChunkPlan(blocks=tuple(blocks))


def _gdn_chunk_rows(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    select: torch.Tensor,
    place: torch.Tensor,
    y_acc: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    lags: torch.Tensor,
    history: torch.Tensor,
    valid: torch.Tensor,
    row_eye: torch.Tensor,
    taps: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a: torch.Tensor,
    dt_bias: torch.Tensor,
    eye_v: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    norm_eps: float,
    gate_activation: str,
    round_native_activations: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``K`` rows of one sequence: :func:`gdn_token_step` for each in turn.

    The per-row work (convolution, gates, L2 norm, gated norm) runs for all rows
    at once; only the delta rule is unrolled over the rows, with the state in
    fp32 throughout.

    Args:
        qkvz: ``[T, W]`` chunk projection; ``ba`` ``[T, BA]``.
        y_acc: ``[T, HV*Dv]`` output rows done so far.
        conv_state: ``[K-1, C]``; ``ssm_state`` ``[1, HV, Dv, Dk]`` fp32.

    Returns:
        ``(y_acc [T, HV*Dv], new_conv [K-1, C], new_ssm [1, HV, Dv, Dk] fp32)``.
    """
    f32 = torch.float32
    act_dtype = qkvz.dtype
    block_rows = select.shape[0]
    conv_dim = 2 * hk * dk + hv * dv
    num_lags = conv_state.shape[0]
    # Exact one-hot fp16 matmul picks; no matmul touches fp32 data.
    x = torch.matmul(select.to(act_dtype), qkvz)
    gate_rows = torch.matmul(select.to(ba.dtype), ba)
    x_raw = x[:, :conv_dim]
    z = x[:, conv_dim:].reshape(block_rows, hv, dv)

    extended = torch.cat([conv_state, x_raw.to(conv_state.dtype)], dim=0)
    lagged = torch.matmul(lags.to(conv_state.dtype), extended)
    acc = x_raw.to(f32) * taps[num_lags]
    for lag in range(1, num_lags + 1):
        rows = lagged[(lag - 1) * block_rows : lag * block_rows]
        acc = acc + rows.to(f32) * taps[num_lags - lag]
    act = _gdn_conv_activation(acc, act_dtype, round_native_activations)
    new_conv = torch.matmul(history.to(conv_state.dtype), extended)

    q, k, v = _gdn_heads(act, hk=hk, hv=hv, dk=dk, dv=dv)
    decay, beta = _gdn_gates(
        gate_rows,
        gate_expand,
        neg_a,
        dt_bias,
        act_dtype,
        hv=hv,
        dk=dk,
        dv=dv,
        round_native_activations=round_native_activations,
    )
    mask = valid.to(f32)
    decay = decay * mask + (1.0 - mask)
    beta = beta * mask
    eye = eye_v.to(f32)
    v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)  # [K, HV, Dv, 1]
    k_rows = k.unsqueeze(2)  # [K, HV, 1, Dk]
    q_rows = q.unsqueeze(2)
    one_hot = row_eye.to(f32)

    h = ssm_state
    core_cols = v_col * 0.0
    for row in range(block_rows):
        h = h * decay[row : row + 1]
        k_row = k_rows[row : row + 1]
        kv = (h * k_row).sum(-1, keepdim=True)  # [1, HV, Dv, 1]
        h = h + (v_col[row : row + 1] - kv) * beta[row : row + 1] * k_row
        core_col = (h * q_rows[row : row + 1]).sum(-1, keepdim=True)
        core_cols = core_cols + one_hot[row] * core_col  # [K, HV, Dv, 1]
    core = (core_cols * eye).sum(-2)  # [K, HV, Dv]

    y = _gdn_gated_norm(
        core,
        z,
        norm_weight,
        act_dtype,
        norm_eps=norm_eps,
        gate_activation=gate_activation,
        round_native_activations=round_native_activations,
    )
    # Place the rows one at a time, as gdn_token_graph places its token: a
    # flat ``[K, HV*Dv]`` view of ``y`` has no feasible stick layout, and rows
    # placed in 3D leave ``y_acc`` in a layout whose downstream MoE plan loses
    # accuracy on Spyre.
    columns = place.to(y.dtype)
    output = y_acc
    for row in range(block_rows):
        output = output + columns[row] * y[row : row + 1].reshape(1, hv * dv)
    return output, new_conv, h


def gdn_chunk_graph(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    select: torch.Tensor,
    place: torch.Tensor,
    y_acc: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    lags: torch.Tensor,
    history: torch.Tensor,
    valid: torch.Tensor,
    row_eye: torch.Tensor,
    taps_hi: torch.Tensor,
    taps_lo: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a_hi: torch.Tensor,
    neg_a_lo: torch.Tensor,
    dt_bias_hi: torch.Tensor,
    dt_bias_lo: torch.Tensor,
    eye_v: torch.Tensor,
    norm_hi: torch.Tensor,
    norm_lo: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    norm_eps: float,
    gate_activation: str = "silu",
    round_native_activations: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The Spyre graph: one :class:`GDNChunkPlan` block of a ``[B, T, W]`` chunk.

    Ported from sglang-spyre's ``gdn_device._prefill_chunk_graph`` (the card
    prefill form ``SPYRE_GDN_PREFILL_FORM=chunk``) with this module's gate and
    norm forms, for each sequence of the batch. Same contract as
    :func:`gdn_token_graph`, with the block's plan tensors in place of the
    selector: the fp16 ``(hi, lo)`` state boundary is crossed once per block,
    not once per token. Returns ``(y_acc, conv_state, ssm_state)``.
    """
    batch_size = qkvz.shape[0]
    hilo = ssm_state.reshape(2, batch_size, hv, dv, dk)
    constants = (
        join_hilo(taps_hi, taps_lo),
        gate_expand,
        join_hilo(neg_a_hi, neg_a_lo),
        join_hilo(dt_bias_hi, dt_bias_lo),
        eye_v,
        join_hilo(norm_hi, norm_lo),
    )
    outputs, convs, his, los = [], [], [], []
    for index in range(batch_size):
        y, conv, h = _gdn_chunk_rows(
            qkvz[index],
            ba[index],
            select,
            place,
            y_acc[index],
            conv_state[index],
            join_hilo(hilo[0, index : index + 1], hilo[1, index : index + 1]),
            lags,
            history,
            valid,
            row_eye,
            *constants,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            norm_eps=norm_eps,
            gate_activation=gate_activation,
            round_native_activations=round_native_activations,
        )
        hi, lo = _split_in_graph(h)
        outputs.append(y)
        convs.append(conv)
        his.append(hi)
        los.append(lo)
    new_ssm = torch.cat([*his, *los], dim=0).reshape(2 * batch_size * hv, dv, dk)
    return torch.stack(outputs), torch.stack(convs), new_ssm


GDNStep = Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def run_gdn_core(
    token_step: GDNStep,
    chunk_step: GDNStep,
    linear_attn: Any,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the DeltaNet core of one layer over a ``[B, T, W]`` chunk on its device.

    A decode token takes one ``token_step`` (:func:`gdn_token_graph`) call; a
    prefill chunk takes one ``chunk_step`` (:func:`gdn_chunk_graph`) call per
    :data:`GDN_CHUNK_ROWS` rows. The chunk's plan is built once per shape and
    cached on ``linear_attn``. Returns ``(core_output, conv_state, ssm_state)``.
    """
    constants: GDNSpyreConstants = linear_attn._spyre_gdn
    batch_size, sequence_length = qkvz.shape[:2]
    core_output: torch.Tensor = torch.zeros(
        batch_size,
        sequence_length,
        constants.value_dim,
        dtype=qkvz.dtype,
        device=qkvz.device,
    )
    plans: dict[tuple[int, torch.dtype, str], Any] = linear_attn._spyre_gdn_plans
    key = (sequence_length, qkvz.dtype, str(qkvz.device))
    if sequence_length == 1:
        if key not in plans:
            plans[key] = token_selectors(1, qkvz.dtype, qkvz.device)
        (selector,) = plans[key]
        return token_step(
            qkvz,
            ba,
            selector,
            core_output,
            conv_state,
            ssm_state,
            *constants.tensors,
            **constants.static(),
        )
    if key not in plans:
        plans[key] = gdn_chunk_plan(
            sequence_length, constants.kernel_size, qkvz.dtype, qkvz.device
        )
    for block in plans[key].blocks:
        core_output, conv_state, ssm_state = chunk_step(
            qkvz,
            ba,
            *block[:2],
            core_output,
            conv_state,
            ssm_state,
            *block[2:],
            *constants.tensors,
            **constants.static(),
        )
    return core_output, conv_state, ssm_state
