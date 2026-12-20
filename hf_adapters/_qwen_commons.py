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

Gated DeltaNet: a Spyre-resident core, one token per compiled graph call.
Ported from sglang-spyre's ``gdn_device`` (the form it runs on the card for
decode and for tree verify), adapted to the Hugging Face Qwen3.5 projection
layout. The causal convolution, gates, q/k L2 norm, delta rule and gated RMSNorm
of one token run as one compiled Spyre graph, shared by every layer: the
per-layer values are tensor inputs and the head counts trace-time constants.
A prefill chunk is stepped through token by token with the same graph; the
token's projection row is picked in-graph by a one-hot selector and its output
lands in its row of an accumulator, so no eager view of a card tensor enters or
leaves the graph.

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
from dataclasses import dataclass
from typing import Any, TypedDict

import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters.hf_common import (
    MOE_TILE,
    PrecomputedRotaryEmbedding,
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
# Multimodal rotary embedding (image-text-to-text)
# ---------------------------------------------------------------------------


class MultimodalRotaryEmbedding(PrecomputedRotaryEmbedding):
    """Select the temporal, height or width position for each rotary frequency.

    Matches the interleaved M-RoPE layout of stock Qwen3.5/Qwen4 text rotary
    embeddings: frequency ``i`` follows the height axis when ``i % 3 == 1`` and
    ``i < 3 * mrope_section[1]``, the width axis when ``i % 3 == 2`` and
    ``i < 3 * mrope_section[2]``, and the temporal axis otherwise. Two-dimensional
    position ids (text-only steps) take the ordinary single-axis path.
    """

    def __init__(self, original_rope: nn.Module, head_dim: int) -> None:
        super().__init__(original_rope, padded_head_dim=head_dim)
        self._axes = torch.zeros(head_dim // 2, dtype=torch.long)
        sections: list[int] | None = getattr(original_rope, "mrope_section", None)
        if sections is None:
            raise ValueError("Qwen multimodal RoPE requires mrope_section")
        for axis in (1, 2):
            self._axes[axis : 3 * sections[axis] : 3] = axis
        self._frequency_indices = torch.arange(head_dim // 2)

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        if position_ids.ndim == 2:
            rotations: torch.Tensor = super().forward(hidden_states, position_ids)
            return rotations

        positions = position_ids.to("cpu").permute(1, 2, 0)[..., self._axes]
        self._extend_cache(int(positions.max()) + 1)
        assert self._freq_cache is not None
        matrices = self._freq_cache.permute(0, 3, 1, 2)
        selected = matrices[positions, self._frequency_indices].permute(0, 1, 3, 4, 2)
        return selected.contiguous().to(hidden_states.device)


# ---------------------------------------------------------------------------
# Device-accurate elementwise numerics
# ---------------------------------------------------------------------------


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + L2NORM_EPS)


def _repeat_heads(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """``[B, HK, D]`` -> ``[B, HK*repeats, D]``, repeating each head in place."""
    if repeats == 1:
        return x
    batch_size, num_heads, dim = x.shape
    return (
        x.unsqueeze(2)
        .expand(batch_size, num_heads, repeats, dim)
        .reshape(batch_size, num_heads * repeats, dim)
    )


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
    # Keep every routed expert index exact during CPU-to-Spyre transport. Model
    # dtypes such as bfloat16 cannot represent every integer above 256.
    expert_indices = (
        expert_indices.to(torch.float32)[..., None]
        .expand(-1, -1, stick_size)
        .contiguous()
    )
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
        expert_indices[..., 0],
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
    # Spyre gathers transport exact integer indices in FP32. Eager CPU
    # validation of the same expert kernel requires an integer index tensor.
    if x.device.type == "cpu":
        expert_indices = expert_indices.to(torch.long)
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
    key_dim = hk * dk
    conv_dim = 2 * key_dim + hv * dv
    history = conv_state.shape[1]
    x_raw = qkvz[:, :conv_dim]
    z = qkvz[:, conv_dim:].reshape(batch_size, hv, dv)

    # Depthwise causal convolution, current token first.
    state = conv_state.to(f32)
    acc = x_raw.to(f32) * taps[history]
    for lag in range(1, history + 1):
        acc = acc + state[:, history - lag] * taps[history - lag]
    # Stock convolution and SiLU each return the model activation dtype.
    # Qwen4's sparse indexer can amplify skipping either rounding boundary.
    act: torch.Tensor = (
        _silu(acc.to(act_dtype).to(f32)).to(act_dtype).to(f32)
        if round_native_activations
        else _silu(acc)
    )
    new_conv = torch.cat(
        [conv_state[:, 1:], x_raw.unsqueeze(1).to(conv_state.dtype)], dim=1
    )

    q = _l2norm(act[:, :key_dim].reshape(batch_size, hk, dk))
    k = _l2norm(act[:, key_dim : 2 * key_dim].reshape(batch_size, hk, dk))
    v = act[:, 2 * key_dim :].reshape(batch_size, hv, dv)
    # Scale before expanding heads: applying the FP32 scalar after the expanded
    # view corrupts repeated query lanes in Spyre's element arrangement.
    q = _repeat_heads(q * (dk**-0.5), hv // hk)
    k = _repeat_heads(k, hv // hk)

    gates = torch.matmul(ba, gate_expand.to(ba.dtype)).to(f32)  # exact one-hot copy
    a_rep = gates[:, : hv * dk].reshape(-1, hv, 1, dk)
    b_rep = gates[:, hv * dk :].reshape(-1, hv, 1, dv)
    # The gate inputs are replicated across each head's lanes; an exact amax
    # over the lanes yields one [B, HV, 1, 1] scalar per head. It broadcasts at
    # the stick, so it combines with operands of either element arrangement
    # (torch-spyre gives the gate path a standard one and the state, cast from
    # fp16, a staggered one).
    decay = _exp_nonpos(neg_a * _softplus(a_rep + dt_bias)).amax(-1, keepdim=True)
    beta: torch.Tensor = _sigmoid(b_rep)
    if round_native_activations:
        beta = beta.to(act_dtype).to(f32)
    beta = beta.amax(-1, keepdim=True)
    eye = eye_v.to(f32)

    h = ssm_state * decay  # [B, HV, Dv, Dk] * [B, HV, 1, 1]
    k_row = k.unsqueeze(2)
    kv = (h * k_row).sum(-1, keepdim=True)  # [B, HV, Dv, 1]
    v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)
    h = h + (v_col - kv) * beta * k_row
    core = ((h * q.unsqueeze(2)).sum(-1, keepdim=True) * eye).sum(-2)  # [B, HV, Dv]

    # Qwen3.5 uses SiLU; Qwen4 checkpoints can use a sigmoid output gate.
    xf: torch.Tensor = core.to(act_dtype).to(f32)
    xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + norm_eps)
    gate: torch.Tensor = (
        _sigmoid(z.to(f32)) if gate_activation == "sigmoid" else _silu(z.to(f32))
    )
    weighted: torch.Tensor = (
        (norm_weight.to(act_dtype) * xf.to(act_dtype)).to(f32)
        if round_native_activations
        else norm_weight * xf.to(act_dtype).to(f32)
    )
    y = (weighted * gate).to(act_dtype)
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
