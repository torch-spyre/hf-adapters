# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre execution for the transformer body of a full Gemma 4 vision tower."""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import apply_multidimensional_rope

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    SpyreUnsupportedFeatureError,
    SpyreUnsupportedModelError,
    _pad_proj_input_simple,
    _pad_proj_output_simple,
    make_cpu_rotary_embedding,
)
from hf_adapters.hf_gemma4 import _gemma4_mlp_activation, _gemma4_rms_norm


def _padded_rms_norm(hidden_states, weight, eps, orig_head_dim):
    dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    variance = (hidden_states * hidden_states).mean(-1, keepdim=True)
    variance = variance * (hidden_states.shape[-1] / orig_head_dim)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    if weight is not None:
        hidden_states = hidden_states * weight.float()
    return hidden_states.to(dtype)


def _clamp(hidden_states, bounds):
    if bounds is None:
        return hidden_states
    return torch.maximum(torch.minimum(hidden_states, bounds[1]), bounds[0])


def _pad_mlp(layers, orig_intermediate, padded_intermediate):
    for layer in layers:
        mlp = layer.mlp
        mlp.gate_proj.linear = _pad_proj_output_simple(
            mlp.gate_proj.linear, 1, orig_intermediate, padded_intermediate
        )
        mlp.up_proj.linear = _pad_proj_output_simple(
            mlp.up_proj.linear, 1, orig_intermediate, padded_intermediate
        )
        mlp.down_proj.linear = _pad_proj_input_simple(
            mlp.down_proj.linear, 1, orig_intermediate, padded_intermediate
        )


@dataclass(frozen=True)
class _Gemma4VisionBlockSpec:
    hidden_size: int
    num_heads: int
    orig_head_dim: int
    padded_head_dim: int
    intermediate_size: int
    activation: str
    scaling: float
    input_norm_eps: float
    q_norm_eps: float
    k_norm_eps: float
    v_norm_eps: float
    post_attention_norm_eps: float
    pre_feedforward_norm_eps: float
    post_feedforward_norm_eps: float
    projection_biases: tuple[bool, ...]
    clipped_projections: tuple[bool, ...]


def _assert_output_clamp_preserves_zero(module, name):
    if not module.use_clipped_linears:
        return
    preserves_zero = torch.all((module.output_min <= 0) & (module.output_max >= 0))
    if not bool(preserves_zero.item()):
        raise ValueError(
            f"{name} output clipping must include zero when attention heads are "
            "padded; otherwise padded channels become nonzero before RMSNorm. "
            f"Got output_min={module.output_min}, output_max={module.output_max}."
        )


def _prepare_clip_bounds(module):
    if not module.use_clipped_linears:
        return
    for which in ("input", "output"):
        for limit in ("min", "max"):
            value = getattr(module, f"{which}_{limit}")
            module.register_buffer(
                f"_spyre_{which}_{limit}",
                value.detach().clone(),
                persistent=False,
            )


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


def _vision_block_spec(layer, num_heads, orig_head_dim, padded_head_dim):
    attn = layer.self_attn
    projections = (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        layer.mlp.gate_proj,
        layer.mlp.up_proj,
        layer.mlp.down_proj,
    )
    activation = layer.mlp.config.hidden_activation
    if activation != "gelu_pytorch_tanh":
        raise SpyreUnsupportedModelError(
            "Gemma 4 vision checkpoints must use "
            "hidden_activation='gelu_pytorch_tanh'; "
            f"got {activation!r}"
        )
    if attn.v_norm.with_scale:
        raise SpyreUnsupportedFeatureError(
            "Scaled Gemma 4 vision V normalization is not supported on Spyre."
        )
    return _Gemma4VisionBlockSpec(
        hidden_size=layer.input_layernorm.weight.numel(),
        num_heads=num_heads,
        orig_head_dim=orig_head_dim,
        padded_head_dim=padded_head_dim,
        intermediate_size=layer.mlp.gate_proj.linear.out_features,
        activation=activation,
        scaling=float(attn.scaling),
        input_norm_eps=layer.input_layernorm.eps,
        q_norm_eps=attn.q_norm.eps,
        k_norm_eps=attn.k_norm.eps,
        v_norm_eps=attn.v_norm.eps,
        post_attention_norm_eps=layer.post_attention_layernorm.eps,
        pre_feedforward_norm_eps=layer.pre_feedforward_layernorm.eps,
        post_feedforward_norm_eps=layer.post_feedforward_layernorm.eps,
        projection_biases=tuple(
            module.linear.bias is not None for module in projections
        ),
        clipped_projections=tuple(module.use_clipped_linears for module in projections),
    )


def _take_projection(state, pos, has_bias, is_clipped):
    weight = state[pos]
    pos += 1
    if has_bias:
        bias = state[pos]
        pos += 1
    else:
        bias = None
    if is_clipped:
        input_bounds = (state[pos], state[pos + 1])
        output_bounds = (state[pos + 2], state[pos + 3])
        pos += 4
    else:
        input_bounds = output_bounds = None
    return weight, bias, input_bounds, output_bounds, pos


def _make_vision_forward(spec):
    def block_forward(state, hidden_states, selected_freqs, position_ids, attn_mask):
        pos = 0
        (
            q_weight,
            q_bias,
            q_input_bounds,
            q_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[0], spec.clipped_projections[0]
        )
        (
            k_weight,
            k_bias,
            k_input_bounds,
            k_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[1], spec.clipped_projections[1]
        )
        (
            v_weight,
            v_bias,
            v_input_bounds,
            v_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[2], spec.clipped_projections[2]
        )
        (
            o_weight,
            o_bias,
            o_input_bounds,
            o_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[3], spec.clipped_projections[3]
        )
        q_norm_weight, k_norm_weight = state[pos : pos + 2]
        pos += 2
        (
            gate_weight,
            gate_bias,
            gate_input_bounds,
            gate_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[4], spec.clipped_projections[4]
        )
        (
            up_weight,
            up_bias,
            up_input_bounds,
            up_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[5], spec.clipped_projections[5]
        )
        (
            down_weight,
            down_bias,
            down_input_bounds,
            down_output_bounds,
            pos,
        ) = _take_projection(
            state, pos, spec.projection_biases[6], spec.clipped_projections[6]
        )
        input_norm_weight, post_attn_norm_weight = state[pos : pos + 2]
        pos += 2
        pre_ffn_norm_weight, post_ffn_norm_weight = state[pos : pos + 2]

        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        hidden_states = _gemma4_rms_norm(
            hidden_states, input_norm_weight, spec.input_norm_eps
        )

        query = F.linear(_clamp(hidden_states, q_input_bounds), q_weight, q_bias)
        query = _clamp(query, q_output_bounds).view(
            bsz, seq_len, spec.num_heads, spec.padded_head_dim
        )
        query = _padded_rms_norm(
            query, q_norm_weight, spec.q_norm_eps, spec.orig_head_dim
        ).transpose(1, 2)

        key = F.linear(_clamp(hidden_states, k_input_bounds), k_weight, k_bias)
        key = _clamp(key, k_output_bounds).view(
            bsz, seq_len, spec.num_heads, spec.padded_head_dim
        )
        key = _padded_rms_norm(
            key, k_norm_weight, spec.k_norm_eps, spec.orig_head_dim
        ).transpose(1, 2)

        value = F.linear(_clamp(hidden_states, v_input_bounds), v_weight, v_bias)
        value = _clamp(value, v_output_bounds).view(
            bsz, seq_len, spec.num_heads, spec.padded_head_dim
        )
        value = _padded_rms_norm(
            value, None, spec.v_norm_eps, spec.orig_head_dim
        ).transpose(1, 2)

        query = apply_multidimensional_rope(
            query, *selected_freqs, position_ids, unsqueeze_dim=1
        ).contiguous()
        key = apply_multidimensional_rope(
            key, *selected_freqs, position_ids, unsqueeze_dim=1
        ).contiguous()
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=spec.scaling,
        )
        attn_output = _clamp(attn_output, o_input_bounds)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_output = F.linear(attn_output, o_weight, o_bias)
        attn_output = _clamp(attn_output, o_output_bounds)
        hidden_states = residual + _gemma4_rms_norm(
            attn_output, post_attn_norm_weight, spec.post_attention_norm_eps
        )

        residual = hidden_states
        hidden_states = _gemma4_rms_norm(
            hidden_states, pre_ffn_norm_weight, spec.pre_feedforward_norm_eps
        )
        gate = F.linear(
            _clamp(hidden_states, gate_input_bounds), gate_weight, gate_bias
        )
        gate = _clamp(gate, gate_output_bounds)
        up = F.linear(_clamp(hidden_states, up_input_bounds), up_weight, up_bias)
        up = _clamp(up, up_output_bounds)
        hidden_states = _gemma4_mlp_activation(gate) * up
        hidden_states = F.linear(
            _clamp(hidden_states, down_input_bounds), down_weight, down_bias
        )
        hidden_states = _clamp(hidden_states, down_output_bounds)
        hidden_states = _gemma4_rms_norm(
            hidden_states, post_ffn_norm_weight, spec.post_feedforward_norm_eps
        )
        return residual + hidden_states

    return block_forward


def _prepare_vision_blocks(layers, num_heads, orig_head_dim, padded_head_dim):
    compiled_by_spec = {}
    state_signature_by_spec = {}
    compiled_blocks = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        if padded_head_dim != orig_head_dim:
            for name, module in (
                ("q_proj", attn.q_proj),
                ("k_proj", attn.k_proj),
                ("v_proj", attn.v_proj),
            ):
                _assert_output_clamp_preserves_zero(module, f"layer {i} {name}")

            # Preserve HF's [H1, H2, W1, W2] layout, padding each axial quarter.
            for proj in (attn.q_proj, attn.k_proj):
                proj.linear = _pad_proj_output_simple(
                    proj.linear, num_heads * 4, orig_head_dim // 4, padded_head_dim // 4
                )
            for norm in (attn.q_norm, attn.k_norm):
                norm.weight = nn.Parameter(
                    F.pad(
                        norm.weight.detach().view(4, orig_head_dim // 4),
                        (0, (padded_head_dim - orig_head_dim) // 4),
                        value=1.0,
                    ).flatten(),
                    requires_grad=False,
                )
            attn.v_proj.linear = _pad_proj_output_simple(
                attn.v_proj.linear, num_heads, orig_head_dim, padded_head_dim
            )
            attn.o_proj.linear = _pad_proj_input_simple(
                attn.o_proj.linear, num_heads, orig_head_dim, padded_head_dim
            )
        for module in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            _prepare_clip_bounds(module)

        spec = _vision_block_spec(layer, num_heads, orig_head_dim, padded_head_dim)
        state = _vision_block_state(layer)
        signature = tuple((tuple(tensor.shape), tensor.dtype) for tensor in state)
        if (
            spec in state_signature_by_spec
            and state_signature_by_spec[spec] != signature
        ):
            raise ValueError(
                f"Gemma 4 vision layer {i} state does not match its compile group"
            )
        state_signature_by_spec.setdefault(spec, signature)
        if spec not in compiled_by_spec:
            compiled_by_spec[spec] = torch.compile(
                _make_vision_forward(spec), dynamic=False, fullgraph=True
            )
        compiled_blocks.append(compiled_by_spec[spec])
    return compiled_blocks


def _build_attention_mask(valid, padded_len, dtype):
    bsz, seq_len = valid.shape
    key_mask = F.pad(valid, (0, padded_len - seq_len), value=False)
    mask = torch.zeros((bsz, 1, 1, padded_len), dtype=dtype)
    return mask.masked_fill(~key_mask[:, None, None, :], -torch.inf)


def prepare_for_spyre(model: Any) -> None:
    tower = model.model.vision_tower
    config = tower.config
    layers = tower.encoder.layers
    if config.num_key_value_heads != config.num_attention_heads:
        raise SpyreUnsupportedFeatureError(
            "Gemma 4 vision GQA is not supported on Spyre; num_key_value_heads "
            "must equal num_attention_heads."
        )
    if config.rope_parameters.get("rope_type") != "axial":
        raise SpyreUnsupportedFeatureError(
            "Gemma 4 vision supports only axial RoPE on Spyre."
        )
    orig_head_dim = config.head_dim
    # Native 64-wide vision heads compile; retain 128-wide alignment otherwise.
    padded_head_dim = (
        BLOCK_SIZE
        if orig_head_dim == BLOCK_SIZE
        else math.ceil(orig_head_dim / (2 * BLOCK_SIZE)) * (2 * BLOCK_SIZE)
    )

    orig_intermediate = config.intermediate_size
    padded_intermediate = math.ceil(orig_intermediate / BLOCK_SIZE) * BLOCK_SIZE
    if padded_intermediate > orig_intermediate:
        _pad_mlp(layers, orig_intermediate, padded_intermediate)

    model._spyre_gemma4_vision_rope = make_cpu_rotary_embedding(
        tower.encoder.rotary_emb
    )
    if tower.config.standardize:
        model._spyre_gemma4_vision_std_bias = tower.std_bias.detach().cpu()
        model._spyre_gemma4_vision_std_scale = tower.std_scale.detach().cpu()
    model._spyre_gemma4_vision_head_dim = padded_head_dim
    model._spyre_gemma4_vision_blocks = _prepare_vision_blocks(
        layers, config.num_attention_heads, orig_head_dim, padded_head_dim
    )


def prefill_vision_tower(model, pixel_values, position_ids):
    tower = model.model.vision_tower
    pixel_values = pixel_values.to("cpu")
    position_ids = position_ids.to("cpu")
    padding_positions = (position_ids == -1).all(dim=-1)
    hidden_states = tower.patch_embedder(pixel_values, position_ids, padding_positions)
    output_dtype = hidden_states.dtype

    seq_len = hidden_states.shape[1]
    padded_len = math.ceil(seq_len / BLOCK_SIZE) * BLOCK_SIZE
    cos, sin = model._spyre_gemma4_vision_rope(hidden_states, position_ids.clamp(min=0))
    extra = (model._spyre_gemma4_vision_head_dim - cos.shape[-1]) // 4
    if extra:
        cos = F.pad(cos.unflatten(-1, (4, -1)), (0, extra), value=1.0).flatten(-2)
        sin = F.pad(sin.unflatten(-1, (4, -1)), (0, extra)).flatten(-2)
    if padded_len > seq_len:
        hidden_states = F.pad(hidden_states, (0, 0, 0, padded_len - seq_len))
        cos = F.pad(cos, (0, 0, 0, padded_len - seq_len), value=1.0)
        sin = F.pad(sin, (0, 0, 0, padded_len - seq_len))

    attn_mask = _build_attention_mask(
        ~padding_positions, padded_len, hidden_states.dtype
    )
    hidden_states = hidden_states.to(DEVICE)
    selected_freqs = (cos.to(DEVICE), sin.to(DEVICE))
    attn_mask = attn_mask.to(DEVICE)
    for layer, block in zip(tower.encoder.layers, model._spyre_gemma4_vision_blocks):
        hidden_states = block(
            _vision_block_state(layer),
            hidden_states,
            selected_freqs,
            position_ids,
            attn_mask,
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
