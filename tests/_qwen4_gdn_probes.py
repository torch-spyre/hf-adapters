# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Temporary intermediate outputs for isolated GDN lowering triage."""

import torch

from hf_adapters._qwen3_5_gdn import (
    _exp_nonpos,
    _l2norm,
    _repeat_heads,
    _sigmoid,
    _silu,
    _softplus,
    _split_in_graph,
    join_hilo,
)


def _probe_step(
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
) -> tuple[torch.Tensor, ...]:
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
    act = _silu(acc)

    q = _l2norm(act[:, :key_dim].reshape(batch_size, hk, dk))
    k = _l2norm(act[:, key_dim : 2 * key_dim].reshape(batch_size, hk, dk))
    v = act[:, 2 * key_dim :].reshape(batch_size, hv, dv)
    q = _repeat_heads(q, hv // hk) * (dk**-0.5)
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
    beta = _sigmoid(b_rep).amax(-1, keepdim=True)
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
    y = (norm_weight * xf.to(act_dtype).to(f32) * gate).to(act_dtype)
    hi, lo = _split_in_graph(h)
    return q.half(), k.half(), (core * 1024.0).half(), xf.half(), gate.half(), y, hi, lo


def gdn_probe_graph(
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
) -> tuple[torch.Tensor, ...]:
    """The Spyre graph: one token of a ``[B, T, W]`` chunk, fp16 state boundary.

    ``selector`` is a ``[1, T, 1]`` one-hot of the token's row (an exact masked
    sum picks the row); ``y_acc`` ``[B, T, HV*Dv]`` carries the rows done so far
    and receives this token's output. Returns ``(y_acc, conv_state, ssm_state)``.
    """
    batch_size = qkvz.shape[0]
    x = (qkvz * selector).sum(1)
    b = (ba * selector).sum(1)
    hilo = ssm_state.reshape(2, batch_size, hv, dv, dk)
    return _probe_step(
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
    )
