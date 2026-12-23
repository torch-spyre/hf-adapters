# Copyright 2025 The Torch-Spyre Authors.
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

"""HuggingFace Transformers adapter for dense text-only Qwen3.5 models.

Qwen3.5 is a hybrid decoder.  Layers selected by ``config.layer_types`` use
one of gated full attention or stateful Gated DeltaNet linear attention.  The
latter has independent convolution and recurrent states, so this adapter uses
heterogeneous entries in the generic generation cache lists.
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_adapters import _qwen_commons, hf_common
from hf_adapters._qwen_commons import _prepare_attention_projections, _rms_norm
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedModelError,
    allocate_kv_cache_tensor,
    apply_rope_matmul,
    embed_text_tokens,
    get_backbone,
    kv_cache_update,
    prepare_lm_head_for_spyre,
    query_validity_mask,
    rope_dim_permutation,
    run_lm_head,
    text_config,
)


def spyre_tp_replicated_linear_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Keep DeltaNet's small scalar gates off the sub-stick all-gather path.

    Each gate emits one scalar per value head. Splitting those few rows across
    ranks requires sub-stick copies during batched decode, unsupported by
    Spyre. The much larger QKV, Z, and output projections remain sharded.
    """
    del tp_size
    return {
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b"))
    }


def _gated_rms_norm(x, gate, norm):
    """Qwen3.5's norm-before-SiLU-gate output normalization."""
    input_dtype = x.dtype
    x_float = x.float()
    x_float = x_float * torch.rsqrt(
        (x_float * x_float).mean(-1, keepdim=True) + norm.variance_epsilon
    )
    # Preserve HF's cast boundary: the normalized value is rounded to the model
    # dtype before the learned weight and fp32 gate are applied.
    normalized = norm.weight * x_float.to(input_dtype)
    return (normalized * F.silu(gate.float())).to(input_dtype)


def _dense_mlp(x, mlp):
    return mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


def _make_attention_block(layer, q_proj, gate_proj, head_dim):
    attn = layer.self_attn
    input_norm = layer.input_layernorm
    post_attention_norm = layer.post_attention_layernorm
    mlp = layer.mlp

    def project_forward(hidden_states, selected_freqs):
        residual = hidden_states
        h = _rms_norm(hidden_states, input_norm)
        batch_size, sequence_length, _ = h.shape

        query = q_proj(h).view(batch_size, sequence_length, -1, head_dim)
        gate = gate_proj(h)
        key = attn.k_proj(h).view(batch_size, sequence_length, -1, head_dim)
        value = attn.v_proj(h).view(batch_size, sequence_length, -1, head_dim)

        query = _rms_norm(query, attn.q_norm).transpose(1, 2)
        key = _rms_norm(key, attn.k_norm).transpose(1, 2)
        value = value.transpose(1, 2)
        query = apply_rope_matmul(query, selected_freqs)
        key = apply_rope_matmul(key, selected_freqs)
        return residual, query, key, value, gate

    def update_cache(key, value, key_cache, value_cache, cache_index):
        return kv_cache_update(key, value, key_cache, value_cache, cache_index)

    def attention_forward(query, key_cache, value_cache, attention_mask):
        return F.scaled_dot_product_attention(
            query,
            key_cache,
            value_cache,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=attn.scaling,
            enable_gqa=True,
        )

    def finish_forward(residual, attention_output, gate):
        batch_size, sequence_length = residual.shape[:2]
        h = attention_output.transpose(1, 2).reshape(batch_size, sequence_length, -1)
        h = residual + attn.o_proj(h * torch.sigmoid(gate))
        residual = h
        h = _rms_norm(h, post_attention_norm)
        return residual + _dense_mlp(h, mlp)

    # Keep separate graph caches for the fixed prefill and one-token decode shapes.
    return (
        torch.compile(project_forward, dynamic=False),
        torch.compile(project_forward, dynamic=False),
        torch.compile(update_cache, dynamic=False),
        torch.compile(update_cache, dynamic=False),
        torch.compile(attention_forward, dynamic=False),
        torch.compile(attention_forward, dynamic=False),
        torch.compile(finish_forward, dynamic=False),
        torch.compile(finish_forward, dynamic=False),
    )


def _causal_conv_prefill(x, conv_state, taps, shift_matrices):
    """Depthwise causal convolution over one fixed, stick-sized prefill chunk."""
    # The history boundary is stick-aligned. A single 128x64 matmul per lag avoids
    # the partial-stick slices and output-stack mutations rejected by Spyre layout
    # propagation, as well as adding matmuls with incompatible element arrangements.
    history = torch.cat((conv_state, x), dim=-1)
    output = x * taps[-1]
    for lag in range(len(taps) - 1):
        shifted = torch.matmul(history, shift_matrices[lag])
        output = output + shifted * taps[-2 - lag]
    return F.silu(output), x


def _causal_conv_decode(x, conv_state, taps, decode_matrices):
    """Update the convolution state using only stick-aligned operands."""
    x_stick = F.pad(x, (0, BLOCK_SIZE - x.shape[-1]))
    output = x_stick * taps[-1]
    for lag in range(1, len(taps)):
        output = output + (conv_state @ decode_matrices[lag - 1]) * taps[-1 - lag]
    new_state = conv_state @ decode_matrices[-2] + x_stick @ decode_matrices[-1]
    return F.silu(output[..., : x.shape[-1]]), new_state


def _conv_decode_constants(
    linear_attn: nn.Module, dtype: torch.dtype
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """CPU conv taps/decode matrices in the activation dtype, cast once per dtype.

    ``prepare_for_spyre`` builds these from the checkpoint's conv weight before
    ``move_model_to_spyre`` casts the model. Being plain tensor attributes (kept
    on CPU on purpose), they skip that cast, so a float32 checkpoint run in fp16
    would otherwise hit a Half/float matmul mismatch in decode.
    """
    cache: dict[
        torch.dtype, tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]
    ] = linear_attn.__dict__.setdefault("_spyre_conv_decode_by_dtype", {})
    if dtype not in cache:
        # Plain (unregistered) attributes live in __dict__, not in Module state.
        taps: tuple[torch.Tensor, ...] = linear_attn.__dict__["_spyre_conv_taps_cpu"]
        matrices: tuple[torch.Tensor, ...] = linear_attn.__dict__[
            "_spyre_conv_decode_matrices_cpu"
        ]
        cache[dtype] = (
            tuple(t.to(dtype) for t in taps),
            tuple(m.to(dtype) for m in matrices),
        )
    return cache[dtype]


def _delta_recurrence(
    query, key, value, a, beta, recurrent_state, a_log_cpu, dt_bias_cpu
):
    """Run the stateful delta rule on CPU, outside Spyre compiled graphs."""
    output_device = value.device
    output_dtype = value.dtype
    query = query.to("cpu", torch.float32)
    key = key.to("cpu", torch.float32)
    value = value.to("cpu", torch.float32)
    a = a.to("cpu", torch.float32)
    decay = -a_log_cpu.exp() * F.softplus(a + dt_bias_cpu)
    beta = beta.to("cpu", torch.float32)
    state = recurrent_state.to("cpu", torch.float32)
    batch_size, sequence_length, num_heads, key_dim = query.shape
    state = state.view(batch_size, num_heads, key_dim, value.shape[-1])
    query = query * (key_dim**-0.5)
    outputs = []
    for index in range(sequence_length):
        q_t = query[:, index]
        k_t = key[:, index]
        v_t = value[:, index]
        state = state * decay[:, index, :, None, None].exp()
        memory = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - memory) * beta[:, index, :, None]
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
    return (
        torch.stack(outputs, dim=1).to(output_device, output_dtype),
        state.reshape_as(recurrent_state).to(
            recurrent_state.device, recurrent_state.dtype
        ),
    )


def _linear_projection(linear_attn, hidden_states):
    batch_size, sequence_length, _ = hidden_states.shape
    mixed_qkv = linear_attn.in_proj_qkv(hidden_states).transpose(1, 2)
    z = linear_attn.in_proj_z(hidden_states).view(
        batch_size, sequence_length, linear_attn.num_v_heads, linear_attn.head_v_dim
    )
    beta = torch.sigmoid(linear_attn.in_proj_b(hidden_states))
    a = linear_attn.in_proj_a(hidden_states)
    return mixed_qkv, z, beta, a


def _linear_split_inputs(linear_attn, mixed_qkv):
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [linear_attn.key_dim, linear_attn.key_dim, linear_attn.value_dim],
        dim=-1,
    )
    return query.clone(), key.clone(), value.clone()


def _linear_normalize_inputs(linear_attn, query, key, value):
    batch_size, sequence_length = query.shape[:2]
    query_heads = query.view(
        batch_size, sequence_length, linear_attn.num_k_heads, linear_attn.head_k_dim
    )
    key_heads = key.view(
        batch_size, sequence_length, linear_attn.num_k_heads, linear_attn.head_k_dim
    )
    query_scale = torch.rsqrt(
        (query_heads * query_heads).sum(dim=-1, keepdim=True) + 1e-6
    ).repeat_interleave(linear_attn.head_k_dim, dim=-1)
    key_scale = torch.rsqrt(
        (key_heads * key_heads).sum(dim=-1, keepdim=True) + 1e-6
    ).repeat_interleave(linear_attn.head_k_dim, dim=-1)
    query = (query * query_scale.flatten(2)).view_as(query_heads)
    key = (key * key_scale.flatten(2)).view_as(key_heads)
    value = value.view(
        batch_size, sequence_length, linear_attn.num_v_heads, linear_attn.head_v_dim
    )
    repeats = linear_attn.num_v_heads // linear_attn.num_k_heads
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    return query, key, value


def _make_spyre_linear_attention_block(
    layer: Any,
) -> tuple[Callable[..., Any], ...]:
    """Keep the convolution and compensated DeltaNet state on the accelerator."""
    linear_attn: Any = layer.linear_attn

    def project(
        hidden_states: torch.Tensor, padding_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h: torch.Tensor = _rms_norm(hidden_states, layer.input_layernorm)
        h = h * padding_mask[:, :, None]
        dtype: torch.dtype = _qwen_commons.core_dtype(h.dtype)
        # Keep the original QKV/Z modules: their TP hooks gather the global
        # projection before the recurrent core consumes it.
        qkvz: torch.Tensor = torch.cat(
            (linear_attn.in_proj_qkv(h), linear_attn.in_proj_z(h)), dim=-1
        )
        return qkvz.to(dtype), linear_attn._spyre_in_proj_ba(h).to(dtype)

    def finish_projection(
        residual: torch.Tensor, core_output: torch.Tensor
    ) -> torch.Tensor:
        output: torch.Tensor = residual + linear_attn.out_proj(
            core_output.to(residual.dtype)
        )
        return output

    def ffn_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = _rms_norm(hidden_states, layer.post_attention_layernorm)
        output: torch.Tensor = hidden_states + _dense_mlp(h, layer.mlp)
        return output

    return (
        torch.compile(project, dynamic=False),
        torch.compile(project, dynamic=False),
        torch.compile(_qwen_commons.gdn_token_graph, dynamic=False, fullgraph=True),
        torch.compile(finish_projection, dynamic=False),
        torch.compile(finish_projection, dynamic=False),
        torch.compile(ffn_forward, dynamic=False),
        torch.compile(ffn_forward, dynamic=False),
    )


def _run_spyre_linear_attention_chunk(
    compiled_block: tuple[Callable[..., Any], ...],
    linear_attn: Any,
    hidden_states: torch.Tensor,
    padding_mask: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a prefill chunk or decode token without moving DeltaNet state to CPU."""
    (
        prefill_project,
        decode_project,
        token_step,
        prefill_output,
        decode_output,
        prefill_ffn,
        decode_ffn,
    ) = compiled_block
    decode: bool = hidden_states.shape[1] == 1
    project: Callable[..., Any] = decode_project if decode else prefill_project
    finish: Callable[..., Any] = decode_output if decode else prefill_output
    ffn: Callable[..., Any] = decode_ffn if decode else prefill_ffn
    constants: _qwen_commons.GDNSpyreConstants = linear_attn._spyre_gdn
    qkvz, ba = project(hidden_states, padding_mask)
    core_output: torch.Tensor = torch.zeros(
        *hidden_states.shape[:2],
        constants.value_dim,
        dtype=qkvz.dtype,
        device=hidden_states.device,
    )
    selector_key: tuple[int, torch.dtype, str] = (
        hidden_states.shape[1],
        qkvz.dtype,
        str(qkvz.device),
    )
    selectors: tuple[torch.Tensor, ...] | None = linear_attn._spyre_gdn_selectors.get(
        selector_key
    )
    if selectors is None:
        selectors = _qwen_commons.token_selectors(
            hidden_states.shape[1], qkvz.dtype, qkvz.device
        )
        linear_attn._spyre_gdn_selectors[selector_key] = selectors
    for selector in selectors:
        core_output, conv_state, recurrent_state = token_step(
            qkvz,
            ba,
            selector,
            core_output,
            conv_state,
            recurrent_state,
            *constants.tensors,
            **constants.static(),
        )
    output: torch.Tensor = ffn(finish(hidden_states, core_output))
    return output, conv_state, recurrent_state


def _make_linear_attention_block(layer: Any) -> tuple[Callable[..., Any], ...]:
    if hasattr(layer.linear_attn, "_spyre_gdn"):
        return _make_spyre_linear_attention_block(layer)
    linear_attn = layer.linear_attn
    input_norm = layer.input_layernorm
    post_attention_norm = layer.post_attention_layernorm
    mlp = layer.mlp

    def finish_norm(z, core_output):
        batch_size, sequence_length = z.shape[:2]
        return _gated_rms_norm(
            core_output.reshape(-1, linear_attn.head_v_dim),
            z.reshape(-1, linear_attn.head_v_dim),
            linear_attn.norm,
        ).view(batch_size, sequence_length, -1)

    def finish_projection(residual, core_output):
        return residual + linear_attn.out_proj(core_output)

    def split_inputs(conv_output):
        return _linear_split_inputs(linear_attn, conv_output)

    def normalize_inputs(query, key, value):
        return _linear_normalize_inputs(linear_attn, query, key, value)

    def ffn_forward(hidden_states):
        residual = hidden_states
        h = _rms_norm(hidden_states, post_attention_norm)
        return residual + _dense_mlp(h, mlp)

    def project_hidden(hidden_states, padding_mask):
        h = _rms_norm(hidden_states, input_norm)
        return h * padding_mask[:, :, None]

    def project_values(h):
        return _linear_projection(linear_attn, h)

    def conv_prefill(mixed_qkv, conv_state):
        conv_output, _ = _causal_conv_prefill(
            mixed_qkv,
            conv_state,
            linear_attn._spyre_conv_taps,
            linear_attn._spyre_conv_shift_matrices,
        )
        return conv_output

    def conv_decode(mixed_qkv, conv_state):
        x_cpu: torch.Tensor = mixed_qkv.to("cpu")
        taps, decode_matrices = _conv_decode_constants(linear_attn, x_cpu.dtype)
        output, new_state = _causal_conv_decode(
            x_cpu,
            conv_state.to("cpu", x_cpu.dtype),
            taps,
            decode_matrices,
        )
        return output, new_state.to(conv_state.device, conv_state.dtype)

    return (
        torch.compile(project_hidden, dynamic=False),
        torch.compile(project_hidden, dynamic=False),
        torch.compile(project_values, dynamic=False),
        torch.compile(project_values, dynamic=False),
        conv_prefill,
        conv_decode,
        split_inputs,
        split_inputs,
        normalize_inputs,
        normalize_inputs,
        torch.compile(finish_norm, dynamic=False),
        torch.compile(finish_norm, dynamic=False),
        torch.compile(finish_projection, dynamic=False),
        torch.compile(finish_projection, dynamic=False),
        torch.compile(ffn_forward, dynamic=False),
        torch.compile(ffn_forward, dynamic=False),
    )


def _padding_mask(attention_mask, sequence_length, cache_index):
    """Recover the per-token validity mask from the additive causal mask."""
    return query_validity_mask(attention_mask)


def _run_full_attention_layer(
    compiled_block,
    hidden_states,
    selected_freqs,
    attn_mask,
    key_caches,
    value_caches,
    index,
    cache_index,
    *,
    decode,
):
    """Run one gated full-attention layer, updating its KV cache in the lists."""
    if len(compiled_block) == 2:
        # The MoE sibling shares this runner and retains its fused
        # attention-plus-experts protocol.
        block = compiled_block[1] if decode else compiled_block[0]
        hidden_states, key_caches[index], value_caches[index] = block(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_caches[index],
            value_caches[index],
            cache_index,
        )
        return hidden_states
    (
        project_prefill,
        project_decode,
        cache_prefill,
        cache_decode,
        attention_prefill,
        attention_decode,
        finish_prefill,
        finish_decode,
    ) = compiled_block
    project = project_decode if decode else project_prefill
    update_cache = cache_decode if decode else cache_prefill
    attention = attention_decode if decode else attention_prefill
    finish = finish_decode if decode else finish_prefill
    residual, query, key, value, gate = project(hidden_states, selected_freqs)
    key_caches[index], value_caches[index] = update_cache(
        key,
        value,
        key_caches[index],
        value_caches[index],
        cache_index,
    )
    attention_output = attention(
        query, key_caches[index], value_caches[index], attn_mask
    )
    return finish(residual, attention_output, gate)


def _run_backbone_forward(
    model: Any,
    input_ids: torch.Tensor | None,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    backbone = get_backbone(model)
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("Qwen3.5 requires input_ids or inputs_embeds")
        hidden_states = embed_text_tokens(model, input_ids)
    else:
        hidden_states = inputs_embeds
    selected_freqs = model._spyre_rope(hidden_states, position_ids)
    padding_mask = _padding_mask(attn_mask, hidden_states.shape[1], cache_index)
    decode = hidden_states.shape[1] == 1

    for index, layer_type in enumerate(text_config(model.config).layer_types):
        compiled_block = model._spyre_compiled_blocks[index]
        if layer_type == "full_attention":
            hidden_states = _run_full_attention_layer(
                compiled_block,
                hidden_states,
                selected_freqs,
                attn_mask,
                key_caches,
                value_caches,
                index,
                cache_index,
                decode=decode,
            )
        elif len(compiled_block) == 7:
            hidden_states, conv_state, recurrent_state = (
                _run_spyre_linear_attention_chunk(
                    compiled_block,
                    backbone.layers[index].linear_attn,
                    hidden_states,
                    padding_mask,
                    key_caches[index],
                    value_caches[index],
                )
            )
            # Chunked prefill passes shallow list copies. Update the original
            # tensors so the following chunk and decode see the same state.
            key_caches[index].copy_(conv_state)
            value_caches[index].copy_(recurrent_state)
        else:
            (
                hidden_prefill,
                hidden_decode,
                values_prefill,
                values_decode,
                conv_prefill,
                conv_decode,
                split_prefill,
                split_decode,
                normalize_prefill,
                normalize_decode,
                norm_prefill,
                norm_decode,
                output_prefill,
                output_decode,
                prefill_ffn,
                decode_ffn,
            ) = compiled_block
            project_hidden = hidden_decode if decode else hidden_prefill
            project_values = values_decode if decode else values_prefill
            conv = conv_decode if decode else conv_prefill
            split_inputs = split_decode if decode else split_prefill
            normalize_inputs = normalize_decode if decode else normalize_prefill
            finish_norm = norm_decode if decode else norm_prefill
            finish_projection = output_decode if decode else output_prefill
            ffn = decode_ffn if decode else prefill_ffn
            conv_state = key_caches[index]
            recurrent_state = value_caches[index]
            residual = hidden_states
            h = project_hidden(hidden_states, padding_mask)
            mixed_qkv, z, beta, a = project_values(h)
            if decode:
                conv_output_cpu, new_conv_state = conv(mixed_qkv, conv_state)
            else:
                conv_output = conv(mixed_qkv, conv_state)
                conv_output_cpu = conv_output.to("cpu")
                new_conv_state = mixed_qkv
            query, key, value = split_inputs(conv_output_cpu)
            query, key, value = normalize_inputs(query, key, value)
            linear_attn = backbone.layers[index].linear_attn
            core_output, new_recurrent_state = _delta_recurrence(
                query,
                key,
                value,
                a,
                beta,
                recurrent_state,
                linear_attn._spyre_a_log_cpu,
                linear_attn._spyre_dt_bias_cpu,
            )
            core_output = finish_norm(z, core_output.to(z.device, z.dtype))
            hidden_states = finish_projection(residual, core_output)
            hidden_states = ffn(hidden_states)
            # Keep mutation outside the compiled graph. Generic chunked prefill
            # passes a shallow cache-list copy, so replacing its entries would not
            # seed the original state tensors later consumed by decode.
            conv_state.copy_(new_conv_state)
            recurrent_state.copy_(new_recurrent_state)

    output: torch.Tensor = model._spyre_compiled_norm(hidden_states)
    return output


def _run_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    hidden_states = _run_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    return run_lm_head(model, hidden_states)


def _allocate_caches(
    model: Any,
    batch_size: int,
    max_cache_len: int,
    dtype: torch.dtype,
    device: str | torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    cfg = text_config(model.config)
    backbone = get_backbone(model)
    key_caches: list[torch.Tensor] = []
    value_caches: list[torch.Tensor] = []
    for layer_type, layer in zip(cfg.layer_types, backbone.layers):
        if layer_type == "full_attention":
            local_kv_heads = layer.self_attn.k_proj.weight.shape[0] // cfg.head_dim
            key_caches.append(
                allocate_kv_cache_tensor(
                    batch_size,
                    local_kv_heads,
                    max_cache_len,
                    cfg.head_dim,
                    dtype,
                    device,
                )
            )
            value_caches.append(
                allocate_kv_cache_tensor(
                    batch_size,
                    local_kv_heads,
                    max_cache_len,
                    cfg.head_dim,
                    dtype,
                    device,
                )
            )
        elif hasattr(layer.linear_attn, "_spyre_gdn"):
            constants: _qwen_commons.GDNSpyreConstants = layer.linear_attn._spyre_gdn
            key_caches.append(
                torch.zeros(
                    batch_size,
                    constants.kernel_size - 1,
                    constants.conv_dim,
                    dtype=_qwen_commons.core_dtype(dtype),
                    device=device,
                )
            )
            value_caches.append(
                torch.zeros(
                    2 * batch_size * constants.num_v_heads,
                    constants.head_v_dim,
                    constants.head_k_dim,
                    dtype=torch.float16,
                    device=device,
                )
            )
        else:
            conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            conv_dim += cfg.linear_num_value_heads * cfg.linear_value_head_dim
            key_caches.append(
                torch.zeros(
                    batch_size,
                    conv_dim,
                    BLOCK_SIZE,
                    dtype=dtype,
                    device=device,
                )
            )
            # The reference DeltaNet recurrence accumulates and caches this
            # matrix in fp32. Keep it on CPU because the recurrence is staged
            # there, avoiding a bf16 round-trip after every layer/token.
            value_caches.append(
                torch.zeros(
                    batch_size * cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                    dtype=torch.float32,
                    device="cpu",
                )
            )
    return key_caches, value_caches


def _prepare_spyre_linear_attention_constants(linear_attn: Any) -> None:
    """Prepare the device DeltaNet core and its fused scalar-gate projection."""
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d"):
        if getattr(linear_attn, name).bias is not None:
            raise SpyreUnsupportedModelError(
                f"Qwen3.5 linear_attn.{name} has a bias unsupported by Spyre DeltaNet"
            )
    if linear_attn.head_k_dim % BLOCK_SIZE or linear_attn.head_v_dim % BLOCK_SIZE:
        raise SpyreUnsupportedModelError(
            "Qwen3.5 DeltaNet head dimensions must span whole Spyre sticks"
        )
    constants: _qwen_commons.GDNSpyreConstants = _qwen_commons.prepare_gdn_constants(
        linear_attn, hf_common.DEVICE
    )
    constants.round_native_activations = True
    linear_attn._spyre_gdn = constants
    linear_attn._spyre_gdn_selectors = {}
    ba_weight: torch.Tensor = _qwen_commons.pad_ba_weight(
        linear_attn.in_proj_b.weight.detach().cpu(),
        linear_attn.in_proj_a.weight.detach().cpu(),
    )
    projection = nn.Linear(
        ba_weight.shape[1], ba_weight.shape[0], bias=False, dtype=ba_weight.dtype
    )
    projection.weight = nn.Parameter(ba_weight, requires_grad=False)
    linear_attn._spyre_in_proj_ba = projection
    for name in ("in_proj_b", "in_proj_a", "conv1d"):
        setattr(linear_attn, name, nn.Identity())


def _prepare_linear_attention_constants(linear_attn: Any) -> None:
    if hf_common.DEVICE != "cpu":
        _prepare_spyre_linear_attention_constants(linear_attn)
        return
    conv_weight = linear_attn.conv1d.weight[:, 0, :].detach().to("cpu")
    taps_cpu = tuple(
        conv_weight[:, index].reshape(1, -1, 1).contiguous()
        for index in range(linear_attn.conv_kernel_size)
    )
    linear_attn._spyre_conv_taps = nn.ParameterList(
        nn.Parameter(tap.clone(), requires_grad=False) for tap in taps_cpu
    )
    # Plain tensor attributes stay on CPU when the registered model state moves.
    linear_attn._spyre_conv_taps_cpu = tuple(tap.clone() for tap in taps_cpu)

    shift_matrices = torch.zeros(
        linear_attn.conv_kernel_size - 1,
        2 * BLOCK_SIZE,
        BLOCK_SIZE,
        dtype=conv_weight.dtype,
    )
    for lag in range(1, linear_attn.conv_kernel_size):
        shift_matrices[
            lag - 1,
            BLOCK_SIZE - lag : 2 * BLOCK_SIZE - lag,
            :,
        ] = torch.eye(BLOCK_SIZE, dtype=conv_weight.dtype)
    linear_attn._spyre_conv_shift_matrices = nn.Parameter(
        shift_matrices, requires_grad=False
    )

    identity = torch.eye(BLOCK_SIZE, dtype=conv_weight.dtype)
    decode_matrices = []
    for lag in range(1, linear_attn.conv_kernel_size):
        selector = torch.zeros(BLOCK_SIZE, 1, dtype=conv_weight.dtype)
        selector[-lag, 0] = 1
        decode_matrices.append(selector)
    shift_state = torch.roll(identity, -1, dims=1)
    shift_state[0, -1] = 0
    append_token = torch.zeros(BLOCK_SIZE, BLOCK_SIZE, dtype=conv_weight.dtype)
    append_token[0, -1] = 1
    decode_matrices.extend((shift_state, append_token))
    linear_attn._spyre_conv_decode_matrices_cpu = tuple(decode_matrices)
    linear_attn._spyre_a_log_cpu = (
        linear_attn.A_log.detach().to("cpu", torch.float32).clone().contiguous()
    )
    linear_attn._spyre_dt_bias_cpu = (
        linear_attn.dt_bias.detach().to("cpu", torch.float32).clone().contiguous()
    )
    linear_attn.conv1d = nn.Identity()


def _setup_qwen3_5_text_decoder(
    model: Any,
) -> tuple[Any, Any, torch.Tensor | None]:
    """Prepare shared Qwen3.5 state, leaving block construction to the caller."""
    cfg = text_config(model.config)
    backbone = get_backbone(model)
    unsupported = set(cfg.layer_types) - {"full_attention", "linear_attention"}
    if unsupported:
        raise ValueError(f"Unsupported Qwen3.5 layer types: {sorted(unsupported)}")
    if len(cfg.layer_types) != len(backbone.layers):
        raise ValueError(
            "Qwen3.5 layer_types must contain one entry per transformer layer, "
            f"got {len(cfg.layer_types)} entries for {len(backbone.layers)} layers"
        )
    if cfg.hidden_act != "silu":
        raise ValueError(f"Unsupported Qwen3.5 activation: {cfg.hidden_act}")
    if cfg.linear_num_value_heads % cfg.linear_num_key_heads:
        raise ValueError(
            "linear_num_value_heads must be divisible by linear_num_key_heads"
        )
    if not 0 < cfg.linear_conv_kernel_dim <= BLOCK_SIZE:
        raise ValueError(
            f"Qwen3.5 linear_conv_kernel_dim must be between 1 and {BLOCK_SIZE}, "
            f"got {cfg.linear_conv_kernel_dim}"
        )
    if cfg.head_dim // 2 < BLOCK_SIZE:
        raise ValueError(
            f"Qwen3.5 head_dim={cfg.head_dim} is too small for Spyre RoPE; head padding is not implemented"
        )

    rope_dim = int(
        (cfg.rope_parameters or {}).get("partial_rotary_factor", 1.0) * cfg.head_dim
    )
    if rope_dim % 2:
        raise ValueError(f"Qwen3.5 rotary dimension must be even, got {rope_dim}")
    non_rotary_dim = cfg.head_dim - rope_dim
    if non_rotary_dim % 2:
        raise ValueError(
            f"Qwen3.5 non-rotary dimension must be even, got {non_rotary_dim}"
        )

    model._spyre_rope = PrecomputedRotaryEmbedding(
        backbone.rotary_emb, padded_head_dim=cfg.head_dim
    )
    model._spyre_head_dim = cfg.head_dim
    model._spyre_cache_allocator = _allocate_caches
    model._spyre_prefill_chunk_size = BLOCK_SIZE
    prepare_lm_head_for_spyre(model)
    model._spyre_q_projs = nn.ModuleList()
    model._spyre_gate_projs = nn.ModuleList()

    def final_norm(hidden_states: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = _rms_norm(hidden_states, backbone.norm)
        return output

    model._spyre_compiled_norm = torch.compile(final_norm, dynamic=False)

    rope_permutation = (
        rope_dim_permutation(cfg.head_dim, rope_dim)
        if rope_dim != cfg.head_dim
        else None
    )
    return cfg, backbone, rope_permutation


def prepare_for_spyre(model: Any) -> None:
    """Apply dense text-only Qwen3.5 adaptations in-place."""
    cfg, backbone, rope_permutation = _setup_qwen3_5_text_decoder(model)
    compiled_blocks = []

    for layer_type, layer in zip(cfg.layer_types, backbone.layers):
        if layer_type == "full_attention":
            query_projection, gate_projection = _prepare_attention_projections(
                model, layer, cfg.head_dim, rope_permutation
            )
            compiled_blocks.append(
                _make_attention_block(
                    layer, query_projection, gate_projection, cfg.head_dim
                )
            )
        else:
            _prepare_linear_attention_constants(layer.linear_attn)
            compiled_blocks.append(_make_linear_attention_block(layer))

    model._spyre_compiled_blocks = compiled_blocks
