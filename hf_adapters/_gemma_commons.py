import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch import nn as nn
from torch.distributed import DeviceMesh
from torch.nn import functional as F

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    SpyreUnsupportedModelError,
    apply_rope_matmul,
    get_backbone,
    kv_cache_update,
    text_config,
)
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_REPLICATED,
    SPYRE_REPLICATED_LINEAR,
    SPYRE_ROWWISE,
    grouped_kv_projection_modules,
    spyre_compiled_all_reduce,
)
from hf_adapters.swa_attention import sliding_window_attention

if TYPE_CHECKING:
    from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm


def block_state(block):
    kind, attn = _block_kind_and_attention(block)
    if kind == "writer":
        state = [attn.q_proj.weight, attn.k_proj.weight]
        if attn.q_proj.bias is not None:
            state.extend([attn.q_proj.bias, attn.k_proj.bias])
        if not attn.is_kv_eq_v:
            state.append(attn.v_proj.weight)
            if attn.v_proj.bias is not None:
                state.append(attn.v_proj.bias)
        state.append(attn.o_proj.weight)
        if attn.o_proj.bias is not None:
            state.append(attn.o_proj.bias)
        state.extend([attn.q_norm.weight, attn.k_norm.weight])
    else:
        state = [attn.q_proj.weight]
        if attn.q_proj.bias is not None:
            state.append(attn.q_proj.bias)
        state.append(attn.o_proj.weight)
        if attn.o_proj.bias is not None:
            state.append(attn.o_proj.bias)
        state.append(attn.q_norm.weight)

    state.extend(
        [
            _linear_weight(block.mlp.gate_proj, "gate_proj"),
            _linear_weight(block.mlp.up_proj, "up_proj"),
            _linear_weight(block.mlp.down_proj, "down_proj"),
            block.input_layernorm.weight,
            block.post_attention_layernorm.weight,
            block.pre_feedforward_layernorm.weight,
            block.post_feedforward_layernorm.weight,
        ]
    )
    if block.has_ple:
        state.extend(
            [
                _linear_weight(block.per_layer_input_gate, "per_layer_input_gate"),
                _linear_weight(block.per_layer_projection, "per_layer_projection"),
                block.post_per_layer_input_norm.weight,
            ]
        )
    state.append(block.layer_scalar)
    return tuple(state)


class Gemma4Block(nn.Module):
    """Registered writer or KV-sharing Gemma 4 decoder block."""

    def __init__(
        self,
        layer,
        kind,
        num_q_heads,
        num_kv_heads,
        head_dim,
        is_kv_eq_v,
        has_ple,
    ):
        super().__init__()
        if kind not in ("writer", "shared"):
            raise ValueError(f"Unsupported Gemma 4 block kind: {kind!r}")
        self.kind = kind

        if kind == "writer":
            self.self_attn = Gemma4Attention(
                layer.self_attn,
                num_q_heads,
                num_kv_heads,
                head_dim,
                is_kv_eq_v,
            )
        else:
            # A shared block runs lean Q-only attention against its producer's KV
            # cache: it has no K/V projections or norms and never updates a cache.
            attn = layer.self_attn
            self.q_proj = attn.q_proj
            self.q_norm = attn.q_norm
            self.o_proj = attn.o_proj
            self.scaling = attn.scaling
            self.num_q_heads = num_q_heads
            self.head_dim = head_dim

        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.post_feedforward_layernorm = layer.post_feedforward_layernorm
        self.register_buffer(
            "layer_scalar",
            layer.layer_scalar,
            persistent="layer_scalar" not in layer._non_persistent_buffers_set,
        )
        # E-variant per-layer-embedding submodules (absent on dense 12B/31B).
        self.has_ple = has_ple
        if has_ple:
            self.per_layer_input_gate = layer.per_layer_input_gate
            self.per_layer_projection = layer.per_layer_projection
            self.post_per_layer_input_norm = layer.post_per_layer_input_norm
        self.train(layer.training)

    # This module intentionally owns state without implementing forward(). The
    # shared compiled executor receives its tensors explicitly so structurally
    # identical layers reuse one graph. An eager forward could delegate to that
    # same functional executor in the future without duplicating block semantics.


@dataclass(frozen=True)
class _Gemma4BlockSpec:
    kind: str
    layer_type: str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    activation: str
    is_kv_eq_v: bool
    attention_bias: bool
    tp_group_name: str | None
    has_ple: bool
    ple_dim: int
    scaling: float
    input_norm_eps: float
    q_norm_eps: float
    k_norm_eps: float
    v_norm_eps: float
    post_attention_norm_eps: float
    pre_feedforward_norm_eps: float
    post_feedforward_norm_eps: float
    post_ple_norm_eps: float
    swa_mode: str | None
    window_size: int
    swa_is_causal: bool


def block_spec(
    block: Gemma4Block,
    layer_type: str,
    window_size: int,
    swa_mode: str | None,
    swa_is_causal: bool,
) -> _Gemma4BlockSpec:
    kind, attn = _block_kind_and_attention(block)
    if kind == "writer":
        num_kv_heads = attn.num_kv_heads
        is_kv_eq_v = attn.is_kv_eq_v
        k_norm_eps = attn.k_norm.variance_epsilon
        v_norm_eps = attn.v_norm.variance_epsilon
    else:
        num_kv_heads = 0
        is_kv_eq_v = False
        k_norm_eps = 0.0
        v_norm_eps = 0.0
    activation = block.mlp.config.hidden_activation
    if activation != "gelu_pytorch_tanh":
        raise SpyreUnsupportedModelError(
            "Gemma 4 checkpoints must use hidden_activation='gelu_pytorch_tanh'; "
            f"got {activation!r}"
        )
    attention_bias = attn.q_proj.bias is not None
    attention_projections = [attn.q_proj, attn.o_proj]
    if kind == "writer":
        attention_projections.append(attn.k_proj)
        if not is_kv_eq_v:
            attention_projections.append(attn.v_proj)
    if any(
        (projection.bias is not None) != attention_bias
        for projection in attention_projections
    ):
        raise ValueError(
            "Gemma 4 attention projections must use a consistent bias setting"
        )
    ple_dim = block.per_layer_input_gate.out_features if block.has_ple else 0
    post_ple_eps = (
        block.post_per_layer_input_norm.variance_epsilon if block.has_ple else 0.0
    )
    scaled_norms = [
        ("input_layernorm", block.input_layernorm),
        ("q_norm", attn.q_norm),
        ("post_attention_layernorm", block.post_attention_layernorm),
        ("pre_feedforward_layernorm", block.pre_feedforward_layernorm),
        ("post_feedforward_layernorm", block.post_feedforward_layernorm),
    ]
    if kind == "writer":
        scaled_norms.append(("k_norm", attn.k_norm))
    if block.has_ple:
        scaled_norms.append(
            ("post_per_layer_input_norm", block.post_per_layer_input_norm)
        )
    unscaled = [name for name, norm in scaled_norms if not norm.with_scale]
    if unscaled:
        raise SpyreUnsupportedModelError(
            "Gemma 4 requires scaled RMSNorm for " + ", ".join(unscaled)
        )
    if kind == "writer" and attn.v_norm.with_scale:
        raise SpyreUnsupportedModelError(
            "Gemma 4 requires an unscaled RMSNorm for v_norm"
        )

    # Transformers normally all-reduces rowwise projections in module output
    # hooks. The compiled executor uses their weights through F.linear instead,
    # so carry the process-group name into the graph and reduce explicitly.
    rowwise_projections = (attn.o_proj, block.mlp.down_proj)
    device_meshes: list[DeviceMesh | None] = [
        getattr(projection, "_hf_device_mesh", None)
        for projection in rowwise_projections
    ]
    plans: list[str | None] = [
        getattr(projection, "_hf_tp_plan", None) for projection in rowwise_projections
    ]
    tp_group_name: str | None
    if all(plan in (None, SPYRE_REPLICATED, SPYRE_REPLICATED_LINEAR) for plan in plans):
        # Explicit empty plans still attach a mesh for replicated placement.
        # These weights are complete; reducing their outputs would scale them
        # by the TP degree.
        tp_group_name = None
    else:
        if any(mesh is None for mesh in device_meshes):
            raise ValueError(
                "Gemma 4 TP requires both o_proj and down_proj on a device mesh"
            )
        if any(plan != SPYRE_ROWWISE for plan in plans):
            raise ValueError(
                "Gemma 4 compiled TP requires matching rowwise or replicated "
                "o_proj and down_proj"
            )
        group_names = [
            mesh.get_group().group_name for mesh in device_meshes if mesh is not None
        ]
        if group_names[0] != group_names[1]:
            raise ValueError("Gemma 4 o_proj and down_proj must use the same TP group")
        tp_group_name = group_names[0]

    # Gemma 4's base TP plan deliberately omits the PLE projections. The
    # adapter's plan completion therefore replicates them, and unlike o_proj
    # and down_proj their functional calls need no collective.
    if block.has_ple and tp_group_name is not None:
        ple_projections = (
            block.per_layer_input_gate,
            block.per_layer_projection,
        )
        if any(
            getattr(projection, "_hf_tp_plan", None) != SPYRE_REPLICATED_LINEAR
            for projection in ple_projections
        ):
            raise ValueError("Gemma 4 PLE projections must be replicated for TP")
    return _Gemma4BlockSpec(
        kind=kind,
        layer_type=layer_type,
        num_q_heads=attn.num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=attn.head_dim,
        intermediate_size=block.mlp.gate_proj.out_features,
        activation=activation,
        is_kv_eq_v=is_kv_eq_v,
        attention_bias=attention_bias,
        tp_group_name=tp_group_name,
        has_ple=block.has_ple,
        ple_dim=ple_dim,
        scaling=attn.scaling,
        input_norm_eps=block.input_layernorm.variance_epsilon,
        q_norm_eps=attn.q_norm.variance_epsilon,
        k_norm_eps=k_norm_eps,
        v_norm_eps=v_norm_eps,
        post_attention_norm_eps=block.post_attention_layernorm.variance_epsilon,
        pre_feedforward_norm_eps=block.pre_feedforward_layernorm.variance_epsilon,
        post_feedforward_norm_eps=block.post_feedforward_layernorm.variance_epsilon,
        post_ple_norm_eps=post_ple_eps,
        swa_mode=swa_mode,
        window_size=window_size,
        swa_is_causal=swa_is_causal,
    )


def gemma4_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    weight_in_fp32: bool = False,
) -> torch.Tensor:
    """Normalize with optional FP32 weight multiplication before the final cast.

    The default preserves existing Gemma 4 rounding. The FP32-weight path
    follows stock HF's CPU power operation and uses rsqrt on Spyre.
    """
    x = hidden_states.to(torch.float32)
    variance: torch.Tensor = x.pow(2).mean(-1, keepdim=True) + eps
    inverse: torch.Tensor = (
        variance.pow(-0.5)
        if weight_in_fp32 and hidden_states.device.type != "spyre"
        else torch.rsqrt(variance)
    )
    normed: torch.Tensor = x * inverse
    if weight_in_fp32 and weight is not None:
        normed = normed * weight.float()
    normed = normed.to(hidden_states.dtype)
    return normed if weight is None or weight_in_fp32 else normed * weight


def make_block_forward(
    spec: _Gemma4BlockSpec,
    *,
    rms_norm: Callable[
        [torch.Tensor, torch.Tensor | None, float], torch.Tensor
    ] = gemma4_rms_norm,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a shared executor, allowing model-specific RMSNorm cast ordering."""

    def forward(
        state: tuple[torch.Tensor, ...],
        hidden_states: torch.Tensor,
        selected_freqs: torch.Tensor,
        attn_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor | None,
        per_layer_input: torch.Tensor | None,
        query_row_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = 0
        q_bias: torch.Tensor | None
        k_bias: torch.Tensor | None
        if spec.kind == "writer":
            q_weight, k_weight = state[pos : pos + 2]
            pos += 2
            if spec.attention_bias:
                q_bias, k_bias = state[pos : pos + 2]
                pos += 2
            else:
                q_bias = k_bias = None
            if spec.is_kv_eq_v:
                v_weight = v_bias = None
            else:
                v_weight = state[pos]
                pos += 1
                if spec.attention_bias:
                    v_bias = state[pos]
                    pos += 1
                else:
                    v_bias = None
        else:
            q_weight = state[pos]
            pos += 1
            if spec.attention_bias:
                q_bias = state[pos]
                pos += 1
            else:
                q_bias = None

        o_weight = state[pos]
        pos += 1
        if spec.attention_bias:
            o_bias = state[pos]
            pos += 1
        else:
            o_bias = None
        if spec.kind == "writer":
            q_norm_weight, k_norm_weight = state[pos : pos + 2]
            pos += 2
        else:
            q_norm_weight = state[pos]
            pos += 1
        gate_weight, up_weight, down_weight = state[pos : pos + 3]
        pos += 3
        input_norm_weight, post_attn_norm_weight = state[pos : pos + 2]
        pos += 2
        pre_ffn_norm_weight, post_ffn_norm_weight = state[pos : pos + 2]
        pos += 2
        ple_gate_weight = ple_projection_weight = post_ple_norm_weight = None
        if spec.has_ple:
            ple_gate_weight, ple_projection_weight, post_ple_norm_weight = state[
                pos : pos + 3
            ]
            pos += 3
        layer_scalar = state[pos]

        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        h = rms_norm(hidden_states, input_norm_weight, spec.input_norm_eps)
        q = F.linear(h, q_weight, q_bias).view(
            bsz, seq_len, spec.num_q_heads, spec.head_dim
        )
        q = rms_norm(q, q_norm_weight, spec.q_norm_eps).transpose(1, 2)

        if spec.kind == "writer":
            k_lin = F.linear(h, k_weight, k_bias).view(
                bsz, seq_len, spec.num_kv_heads, spec.head_dim
            )
            if spec.is_kv_eq_v:
                v = rms_norm(k_lin, None, spec.v_norm_eps).transpose(1, 2)
            else:
                assert v_weight is not None
                v = F.linear(h, v_weight, v_bias).view(
                    bsz, seq_len, spec.num_kv_heads, spec.head_dim
                )
                v = rms_norm(v, None, spec.v_norm_eps).transpose(1, 2)
            q = apply_rope_matmul(q, selected_freqs).contiguous()
            k = apply_rope_matmul(
                rms_norm(k_lin, k_norm_weight, spec.k_norm_eps).transpose(1, 2),
                selected_freqs,
            ).contiguous()
            key_cache, value_cache = kv_cache_update(
                k, v, key_cache, value_cache, cache_index
            )
        else:
            q = apply_rope_matmul(q, selected_freqs)

        if spec.layer_type == "sliding_attention" and spec.swa_mode is not None:
            attn_out = sliding_window_attention(
                q,
                key_cache,
                value_cache,
                attn_mask,
                window_size=spec.window_size,
                is_causal=spec.swa_is_causal,
                scale=spec.scaling,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                key_cache,
                value_cache,
                attn_mask=attn_mask,
                dropout_p=0.0,
                scale=spec.scaling,
                enable_gqa=True,
            )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        h = _finish_block(
            spec,
            residual,
            attn_out,
            o_weight,
            o_bias,
            post_attn_norm_weight,
            pre_ffn_norm_weight,
            post_ffn_norm_weight,
            gate_weight,
            up_weight,
            down_weight,
            ple_gate_weight,
            ple_projection_weight,
            post_ple_norm_weight,
            layer_scalar,
            per_layer_input,
            query_row_mask,
            rms_norm,
        )
        return h, key_cache, value_cache

    return forward


def prefill_vision_tower(model, pixel_values, position_ids):
    tower = model.model.vision_tower
    pixel_values = pixel_values.to("cpu")
    position_ids = position_ids.to("cpu")
    padding_positions = (position_ids == -1).all(dim=-1)
    hidden_states = tower.patch_embedder(pixel_values, position_ids, padding_positions)
    output_dtype = hidden_states.dtype

    seq_len = hidden_states.shape[1]
    padded_len = math.ceil(seq_len / BLOCK_SIZE) * BLOCK_SIZE
    rope_matrices = _build_rope_matrices(
        model._spyre_gemma4_vision_inv_freq,
        position_ids,
        model._spyre_gemma4_vision_head_dim,
        hidden_states.dtype,
    )
    if padded_len > seq_len:
        hidden_states = F.pad(hidden_states, (0, 0, 0, padded_len - seq_len))
        identity = torch.zeros(
            hidden_states.shape[0],
            padded_len - seq_len,
            2,
            2,
            model._spyre_gemma4_vision_head_dim // 2,
            dtype=hidden_states.dtype,
        )
        identity[:, :, 0, 0, :] = 1.0
        identity[:, :, 1, 1, :] = 1.0
        rope_matrices = torch.cat([rope_matrices, identity], dim=1)

    attn_mask = _build_attention_mask(
        ~padding_positions, padded_len, hidden_states.dtype
    )
    hidden_states = hidden_states.to(DEVICE)
    rope_matrices = rope_matrices.to(DEVICE)
    attn_mask = attn_mask.to(DEVICE)
    for layer, block in zip(tower.encoder.layers, model._spyre_gemma4_vision_blocks):
        hidden_states = block(
            _vision_block_state(layer), hidden_states, rope_matrices, attn_mask
        ).clone()

    hidden_states = hidden_states[:, :seq_len].to("cpu")
    output_length = pixel_values.shape[-2] // (tower.config.pooling_kernel_size**2)
    hidden_states, pooler_mask = tower.pooler(
        hidden_states,
        position_ids,
        padding_positions,
        output_length,
    )
    hidden_states = hidden_states[pooler_mask]
    if tower.config.standardize:
        hidden_states = (
            hidden_states - model._spyre_gemma4_vision_std_bias.float()
        ) * model._spyre_gemma4_vision_std_scale.float()
    return hidden_states.to(output_dtype)


class Gemma4Attention(nn.Module):
    """Attention executed by the dense Gemma 4 Spyre adapter path.

    On global ``attention_k_eq_v`` layers (``is_kv_eq_v=True``) there is no
    ``v_proj``: V is the raw ``k_proj`` output (before k_norm and RoPE) put
    through ``v_norm``, mirroring stock HF.
    """

    def __init__(
        self,
        attn,
        num_q_heads,
        num_kv_heads,
        head_dim,
        is_kv_eq_v,
        is_sliding=False,
        window_size=None,
        swa_mode=None,
        is_causal=True,
    ):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj  # None when is_kv_eq_v
        self.o_proj = attn.o_proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.v_norm = attn.v_norm
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.is_kv_eq_v = is_kv_eq_v
        self.scaling = attn.scaling  # 1.0 for Gemma 4
        self.is_sliding = is_sliding
        self.window_size = window_size
        self.swa_mode = swa_mode
        self.is_causal = is_causal

    def forward(
        self,
        hidden_states: torch.Tensor,
        selected_freqs: torch.Tensor,
        attn_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(
            bsz, seq_len, self.num_q_heads, self.head_dim
        )
        k_lin = self.k_proj(hidden_states).view(
            bsz, seq_len, self.num_kv_heads, self.head_dim
        )

        if self.is_kv_eq_v:
            v = gemma4_rms_norm(k_lin, None, self.v_norm.variance_epsilon).transpose(
                1, 2
            )
        else:
            v = self.v_proj(hidden_states).view(
                bsz, seq_len, self.num_kv_heads, self.head_dim
            )
            v = gemma4_rms_norm(v, None, self.v_norm.variance_epsilon).transpose(1, 2)

        q = gemma4_rms_norm(
            q, self.q_norm.weight, self.q_norm.variance_epsilon
        ).transpose(1, 2)
        k = gemma4_rms_norm(
            k_lin, self.k_norm.weight, self.k_norm.variance_epsilon
        ).transpose(1, 2)
        q = apply_rope_matmul(q, selected_freqs).contiguous()
        k = apply_rope_matmul(k, selected_freqs).contiguous()
        key_cache, value_cache = kv_cache_update(
            k, v, key_cache, value_cache, cache_index
        )
        if self.is_sliding and self.swa_mode is not None:
            attn_out = sliding_window_attention(
                q,
                key_cache,
                value_cache,
                attn_mask,
                window_size=self.window_size,
                is_causal=self.is_causal,
                scale=self.scaling,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                key_cache,
                value_cache,
                attn_mask=attn_mask,
                dropout_p=0.0,
                scale=self.scaling,
                enable_gqa=True,
            )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), key_cache, value_cache


def _block_kind_and_attention(block):
    if not isinstance(block, Gemma4Block):
        raise TypeError(f"Unsupported Gemma 4 block type: {type(block).__name__}")
    kind = block.kind
    if kind == "writer":
        return kind, block.self_attn
    if kind == "shared":
        return kind, block
    raise ValueError(f"Unsupported Gemma 4 block kind: {kind!r}")


def _finish_block(
    spec: _Gemma4BlockSpec,
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    o_weight: torch.Tensor,
    o_bias: torch.Tensor | None,
    post_attn_norm_weight: torch.Tensor,
    pre_ffn_norm_weight: torch.Tensor,
    post_ffn_norm_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    ple_gate_weight: torch.Tensor | None,
    ple_projection_weight: torch.Tensor | None,
    post_ple_norm_weight: torch.Tensor | None,
    layer_scalar: torch.Tensor,
    per_layer_input: torch.Tensor | None,
    query_row_mask: torch.Tensor | None,
    rms_norm: Callable[
        [torch.Tensor, torch.Tensor | None, float], torch.Tensor
    ] = gemma4_rms_norm,
) -> torch.Tensor:
    # These functional linears bypass the Transformers module hooks which
    # normally complete a rowwise projection. Reduce the rank-local partial
    # sums explicitly, before adding a replicated bias or residual.
    attn_out = F.linear(attn_out, o_weight)
    if spec.tp_group_name is not None:
        attn_out = spyre_compiled_all_reduce(attn_out, spec.tp_group_name)
    if o_bias is not None:
        attn_out = attn_out + o_bias
    h = residual + rms_norm(
        attn_out, post_attn_norm_weight, spec.post_attention_norm_eps
    )

    residual = h
    h = rms_norm(h, pre_ffn_norm_weight, spec.pre_feedforward_norm_eps)
    h = _gemma4_mlp_activation(F.linear(h, gate_weight)) * F.linear(h, up_weight)
    h = F.linear(h, down_weight)
    if spec.tp_group_name is not None:
        h = spyre_compiled_all_reduce(h, spec.tp_group_name)
    h = residual + rms_norm(h, post_ffn_norm_weight, spec.post_feedforward_norm_eps)
    if spec.has_ple:
        assert ple_gate_weight is not None and ple_projection_weight is not None
        assert per_layer_input is not None
        residual = h
        h = F.gelu(F.linear(h, ple_gate_weight), approximate="tanh")
        h = h * per_layer_input
        h = F.linear(h, ple_projection_weight)
        h = rms_norm(h, post_ple_norm_weight, spec.post_ple_norm_eps)
        h = residual + h
    h = h * layer_scalar
    if query_row_mask is not None:
        h = h * query_row_mask
    return h


def _linear_weight(linear, name):
    if linear.bias is not None:
        raise ValueError(f"Gemma 4 {name} bias is not supported")
    return linear.weight


def _gemma4_mlp_activation(hidden_states):
    return F.gelu(hidden_states, approximate="tanh")


def _build_attention_mask(valid, padded_len, dtype):
    bsz, seq_len = valid.shape
    key_mask = F.pad(valid, (0, padded_len - seq_len), value=False)
    mask = torch.zeros((bsz, 1, 1, padded_len), dtype=dtype)
    return mask.masked_fill(~key_mask[:, None, None, :], -torch.inf)


def _build_rope_matrices(inv_freq, position_ids, padded_head_dim, dtype):
    positions = position_ids.to("cpu").clamp(min=0).float()
    angles = positions[..., None] * inv_freq.float()
    cos = angles.cos()
    sin = angles.sin()
    bsz, seq_len, _, quarter = cos.shape
    padded_half = padded_head_dim // 2
    matrices = torch.zeros(bsz, seq_len, 2, 2, padded_half)
    matrices[:, :, 0, 0, :] = 1.0
    matrices[:, :, 1, 1, :] = 1.0
    for axis in range(2):
        start = axis * quarter
        end = start + quarter
        matrices[:, :, 0, 0, start:end] = cos[:, :, axis]
        matrices[:, :, 0, 1, start:end] = -sin[:, :, axis]
        matrices[:, :, 1, 0, start:end] = sin[:, :, axis]
        matrices[:, :, 1, 1, start:end] = cos[:, :, axis]
    return matrices.to(dtype)


def _vision_block_state(layer):
    attn = layer.self_attn
    state = []
    for module in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        state.extend(_projection_state(module))
    state.extend([attn.q_norm.weight, attn.k_norm.weight])
    for module in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
        state.extend(_projection_state(module))
    state.extend(
        [
            layer.input_layernorm.weight,
            layer.post_attention_layernorm.weight,
            layer.pre_feedforward_layernorm.weight,
            layer.post_feedforward_layernorm.weight,
        ]
    )
    return tuple(state)


def _projection_state(module):
    linear = module.linear
    state = [linear.weight]
    if linear.bias is not None:
        state.append(linear.bias)
    if module.use_clipped_linears:
        state.extend(
            [
                module._spyre_input_min,
                module._spyre_input_max,
                module._spyre_output_min,
                module._spyre_output_max,
            ]
        )
    return tuple(state)


SPYRE_TP_CPU_STAGED_MODULES = {
    "model.layers.*.experts.gate_up_proj",
    "model.layers.*.experts.down_proj",
    "model.language_model.layers.*.experts.gate_up_proj",
    "model.language_model.layers.*.experts.down_proj",
}


def spyre_tp_auto_plan_overrides(model: nn.Module, tp_size: int) -> dict[str, str]:
    """Restore Gemma 4 expert TP rules removed from HF 5.26's default plan.

    The compiled MoE blocks need CPU-staged intermediate-dimension shards and
    the expert mesh hook. HF now declares expert placement only in its EP plan,
    whose expert-axis sharding is incompatible with these TP blocks.
    """
    from transformers.distributed.parallel_utils import (
        replace_layer_number_by_wildcard,
    )

    del tp_size
    overrides: dict[str, str] = {}
    for name, module in model.named_modules():
        if not name.endswith(".experts") or "gate_up_proj" not in module._parameters:
            continue
        prefix: str = replace_layer_number_by_wildcard(name)
        overrides[prefix] = "moe_tp_experts"
        overrides[f"{prefix}.gate_up_proj"] = "packed_colwise"
        overrides[f"{prefix}.down_proj"] = "rowwise"
    return overrides


def spyre_tp_grouped_colwise_modules(model: nn.Module, tp_size: int) -> dict[str, int]:
    """Return K/V projections that need replication within rank groups.

    HF's colwise plan splits a projection's output dimension evenly across TP
    ranks. That is only a valid attention shard when every rank receives an
    integral number of ``head_dim``-wide heads. Gemma 4 A4B's full-attention
    layers have two 512-wide KV heads, for example, so TP=4 would otherwise
    produce invalid 256-wide half-heads. Instead, shard those projections into
    two whole heads and replicate each head across its two corresponding ranks.
    """
    backbone = gemma4_backbone(model)
    cfg = text_config(model.config)
    return grouped_kv_projection_modules(
        model,
        (
            (layer.self_attn, layer_cfg.head_dim)
            for layer, layer_cfg in zip(backbone.layers, cfg.per_layer_config)
        ),
        tp_size,
    )


def gemma4_backbone(model: nn.Module) -> Any:
    """Return the Gemma 4 text decoder backbone.

    ``AutoModelForCausalLM`` loads the *as-published* multimodal model
    (``Gemma4ForConditionalGeneration`` / ``Gemma4UnifiedForConditionalGeneration``)
    whose text decoder is nested at ``model.model.language_model`` (a
    ``Gemma4TextModel`` / ``Gemma4UnifiedTextModel`` with ``layers``,
    ``embed_tokens``, ``norm``, ``rotary_emb``). The shared ``get_backbone``
    descends into ``.language_model`` for exactly this case; this wrapper names
    the intent. The ``lm_head`` stays at the top level (``model.lm_head``),
    matching where ``pad_lm_head`` looks.
    """
    return get_backbone(model)


def patch_gemma_rmsnorm(rmsnorm_cls: type[nn.Module]) -> None:
    """Patch a Gemma 2/3 unit-offset ``RMSNorm`` class for Spyre.

    Unlike standard adapters (which leave RMSNorm as stock HF now that PR #2927
    lowers the fp32-upcast pattern), Gemma2/3's RMSNorm needs a dedicated patch
    because it:
      - uses ``self.eps`` (not ``variance_epsilon``),
      - is **unit-offset**: scales by ``(1.0 + weight)`` rather than ``weight``
        (Gemma stores norm weights centered at 0),
      - is always scaled (no scale-free variant — there is no V-norm).

    On Spyre we keep the reduction at input dtype; on CPU we upcast to fp32 to
    match stock HF, whose Gemma RMSNorm computes the norm and the
    ``(1.0 + weight)`` multiply in fp32 before casting back.
    """

    def _forward_fp16(
        self: "Gemma2RMSNorm | Gemma3RMSNorm", hidden_states: torch.Tensor
    ) -> torch.Tensor:
        weight: torch.Tensor = self.weight
        eps: float = self.eps
        if hidden_states.device.type == "spyre":
            variance = (hidden_states * hidden_states).mean(-1, keepdim=True)
            normed = hidden_states * torch.rsqrt(variance + eps)
            return normed * (1.0 + weight)
        # CPU path: fp32 for numerical parity with stock HF.
        xf = hidden_states.float()
        variance = (xf * xf).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + eps)
        xf = xf * (1.0 + weight.float())
        return xf.type_as(hidden_states)

    setattr(rmsnorm_cls, "forward", _forward_fp16)
