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

"""Text generation for Qwen4's hybrid Gated DeltaNet/sparse-attention MoE.

Reuse Qwen3.5's convolution, fp32 CPU delta recurrence, RoPE projection
preparation, and expert kernels. Qwen4's hyper-connections replace ordinary
residual additions and layer norms. The stock PLE (including its large hashed
embedding) and sparse indexer run on CPU with a request-local HF cache.

Requires Transformers with native Qwen4 support; see ARCHITECTURE.md for the
tested upstream revision. Vision, MTP and tensor parallelism are not implemented.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, PreTrainedModel

from hf_adapters import hf_qwen3_5, hf_qwen3_5_moe
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedModelError,
    allocate_kv_cache_tensor,
    apply_rope_matmul,
    embed_text_tokens,
    get_backbone,
    kv_cache_update,
    named_moe_prefill_inputs,
    optional_spyre_config_patch,
    prepare_lm_head_for_spyre,
    prepare_moe_expert_weights,
    query_validity_mask,
    rope_dim_permutation,
    run_lm_head,
    text_config,
)

TensorFn = Callable[..., torch.Tensor]
TupleFn = Callable[..., tuple[torch.Tensor, ...]]


@dataclass
class _RequestState:
    cache: Any
    validity: torch.Tensor
    next_position: int = 0


@dataclass
class _CompiledBlock:
    mix_attention: TupleFn
    mix_mlp: TupleFn
    inject: TensorFn
    project: TupleFn
    finish: TensorFn
    prefill_experts: TensorFn
    decode_experts: TensorFn
    shared_expert: TensorFn
    attention: TensorFn | None = None
    update_cache: TupleFn | None = None


def load_hf_model(
    model_path: str,
    dtype: torch.dtype,
    trust_remote_code: bool | None = None,
) -> PreTrainedModel:
    """Load stock text weights, excluding the checkpoint's vision/MTP modules."""
    model_class: type[PreTrainedModel] = getattr(
        import_module("transformers.models.qwen4_moe.modeling_qwen4_moe"),
        "Qwen4MoeForCausalLM",
    )

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    model: PreTrainedModel = model_class.from_pretrained(
        model_path,
        config=text_config(config),
        dtype=dtype,
        device_map="cpu",
        use_kernels=False,
        trust_remote_code=trust_remote_code,
    )
    return model


def _group_rms_norm(x: torch.Tensor, norm: Any) -> torch.Tensor:
    """Use Qwen3.5's RMSNorm semantics independently in each residual stream."""
    if norm.group_size is None:
        result: torch.Tensor = hf_qwen3_5._rms_norm(x, norm)
        return result
    grouped = x.float().unflatten(-1, (-1, norm.group_size))
    normalized = grouped * torch.rsqrt(
        (grouped * grouped).mean(-1, keepdim=True) + norm.eps
    )
    result = (normalized.flatten(-2) * (1 + norm.weight.float())).to(x.dtype)
    return result


def _mix_hyper_connection(x: torch.Tensor, connection: Any) -> tuple[torch.Tensor, ...]:
    normalized = _group_rms_norm(x, connection.hc_norm)
    weights = F.silu(connection.input_mix_weight_down(normalized) / connection.hc_count)
    weights = torch.sigmoid(connection.input_mix_weight_up(weights))
    streams = (connection.hc_count, connection.hidden_size)
    mixed = (weights.unflatten(-1, streams) * normalized.unflatten(-1, streams)).mean(
        -2
    )
    if connection.block_inject_weight is None:
        return (mixed,)
    injection = 2 * torch.sigmoid(
        connection.block_inject_weight(normalized) / connection.hc_count
    )
    return mixed, x, injection


def _inject(
    residual: torch.Tensor, output: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    streams = residual.shape[-1] // output.shape[-1]
    if weights.shape[-1] != streams:
        # A full stick per scalar gate prevents the decode layout solver from
        # packing the stream axis and the hidden-feature axis into one stick.
        hidden = output.unflatten(-1, (-1, BLOCK_SIZE)).unsqueeze(-3)
        gates = weights.unflatten(-1, (streams, 1, BLOCK_SIZE))
        result: torch.Tensor = residual + (hidden * gates).flatten(-3)
        return result
    return residual + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def _prepare_hyper_connection(connection: Any) -> None:
    projection: nn.Linear | None = connection.block_inject_weight
    if projection is None:
        return
    expanded = nn.Linear(
        projection.in_features,
        projection.out_features * BLOCK_SIZE,
        bias=False,
        dtype=projection.weight.dtype,
        device=projection.weight.device,
    )
    expanded.weight = nn.Parameter(
        projection.weight.detach().repeat_interleave(BLOCK_SIZE, dim=0),
        requires_grad=False,
    )
    connection.block_inject_weight = expanded


def _finish_linear(
    z: torch.Tensor, output: torch.Tensor, linear_attn: Any
) -> torch.Tensor:
    """Qwen4 permits sigmoid output gating as well as Qwen3.5's SiLU."""
    norm: Any = linear_attn.norm
    core = output.reshape(-1, linear_attn.head_v_dim)
    gate = z.reshape_as(core)
    if norm.activation == "silu":
        normalized: torch.Tensor = hf_qwen3_5._gated_rms_norm(core, gate, norm)
    else:
        core_float = core.float()
        normalized = core_float * torch.rsqrt(
            (core_float * core_float).mean(-1, keepdim=True) + norm.variance_epsilon
        )
        normalized = norm.weight * normalized.to(core.dtype)
        normalized = (normalized * torch.sigmoid(gate.float())).to(core.dtype)
    result: torch.Tensor = linear_attn.out_proj(
        normalized.reshape(z.shape[0], z.shape[1], -1)
    )
    return result


def _make_compiled_block(
    layer: Any, q_proj: nn.Module | None, gate_proj: nn.Module | None, head_dim: int
) -> _CompiledBlock:
    mlp: Any = layer.mlp

    def mix_attention(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return _mix_hyper_connection(x, layer.attn_hyper_connection)

    def mix_mlp(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return _mix_hyper_connection(x, layer.mlp_hyper_connection)

    def prefill_experts(x: torch.Tensor, routing: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = hf_qwen3_5_moe._prefill_routed_experts(x, routing, mlp)
        return output

    def decode_experts(
        x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        output: torch.Tensor = hf_qwen3_5_moe._decode_routed_experts(
            x, weights, indices, mlp, mlp.gate.top_k, BLOCK_SIZE
        )
        return output

    def shared_expert(x: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
        shared: torch.Tensor = hf_qwen3_5_moe._shared_expert(x, mlp)
        return routed + shared

    project: TupleFn
    finish: TensorFn
    compiled_attention: TensorFn | None = None
    update_cache: TupleFn | None = None
    if layer.layer_type == "linear_attention":
        linear_attn: Any = layer.linear_attn

        def project_linear(
            x: torch.Tensor, validity: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            output: tuple[torch.Tensor, ...] = hf_qwen3_5._linear_projection(
                linear_attn, x * validity[:, :, None]
            )
            return output

        def finish_linear(z: torch.Tensor, core: torch.Tensor) -> torch.Tensor:
            return _finish_linear(z, core, linear_attn)

        project = torch.compile(project_linear, dynamic=False)
        finish = torch.compile(finish_linear, dynamic=False)
    else:
        attn: Any = layer.self_attn
        assert q_proj is not None and gate_proj is not None
        query_projection: nn.Module = q_proj
        gate_projection: nn.Module = gate_proj

        def project_attention(
            x: torch.Tensor, freqs: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            batch, length = x.shape[:2]
            q = query_projection(x).view(batch, length, -1, head_dim)
            k = attn.k_proj(x).view(batch, length, -1, head_dim)
            v = attn.v_proj(x).view(batch, length, -1, head_dim).transpose(1, 2)
            q = _group_rms_norm(q, attn.q_norm).transpose(1, 2)
            k = _group_rms_norm(k, attn.k_norm).transpose(1, 2)
            return (
                apply_rope_matmul(q, freqs),
                apply_rope_matmul(k, freqs),
                v,
                gate_projection(x),
            )

        def attention(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=0.0,
                scale=attn.scaling,
                enable_gqa=True,
            )

        def finish_attention(output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            h = output.transpose(1, 2).reshape(gate.shape)
            result: torch.Tensor = attn.o_proj(h * torch.sigmoid(gate))
            return result

        project = torch.compile(project_attention, dynamic=False)
        finish = torch.compile(finish_attention, dynamic=False)
        compiled_attention = torch.compile(attention, dynamic=False)
        update_cache = torch.compile(kv_cache_update, dynamic=False)
    return _CompiledBlock(
        mix_attention=torch.compile(mix_attention, dynamic=False),
        mix_mlp=torch.compile(mix_mlp, dynamic=False),
        inject=torch.compile(_inject, dynamic=False),
        project=project,
        finish=finish,
        prefill_experts=torch.compile(prefill_experts, dynamic=False, fullgraph=True),
        decode_experts=torch.compile(decode_experts, dynamic=False, fullgraph=True),
        shared_expert=torch.compile(shared_expert, dynamic=False),
        attention=compiled_attention,
        update_cache=update_cache,
    )


def _allocate_caches(
    model: Any, batch_size: int, max_cache_len: int, dtype: torch.dtype, device: str
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    from transformers import DynamicCache

    cfg: Any = text_config(model.config)
    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    for layer in get_backbone(model).layers:
        if layer.layer_type == "linear_attention":
            attn: Any = layer.linear_attn
            keys.append(
                torch.zeros(
                    batch_size, attn.conv_dim, BLOCK_SIZE, dtype=dtype, device=device
                )
            )
            values.append(
                torch.zeros(
                    batch_size * attn.num_v_heads,
                    attn.head_k_dim,
                    attn.head_v_dim,
                    dtype=torch.float32,
                )
            )
        else:
            heads = layer.self_attn.k_proj.weight.shape[0] // cfg.head_dim
            keys.append(
                allocate_kv_cache_tensor(
                    batch_size, heads, max_cache_len, cfg.head_dim, dtype, device
                )
            )
            values.append(
                allocate_kv_cache_tensor(
                    batch_size, heads, max_cache_len, cfg.head_dim, dtype, device
                )
            )
    # Keep side state with a CPU sentinel in the cache lists. Common prefill
    # copies/slices 4D KV entries but preserves this tensor and its metadata.
    marker: Any = torch.zeros(1)
    marker._qwen4_state = _RequestState(
        DynamicCache(config=cfg),
        torch.zeros(batch_size, max_cache_len, dtype=torch.long),
    )
    keys.append(marker)
    values.append(marker)
    return keys, values


def _linear_attention(
    block: _CompiledBlock,
    attn: Any,
    x: torch.Tensor,
    validity: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> torch.Tensor:
    qkv, z, beta, a = block.project(x, validity)
    if x.shape[1] == 1:
        conv_output, new_conv = hf_qwen3_5._causal_conv_decode(
            qkv.to("cpu"),
            conv_state.to("cpu"),
            attn._spyre_conv_taps_cpu,
            attn._spyre_conv_decode_matrices_cpu,
        )
    elif x.shape[1] == BLOCK_SIZE:
        conv_output, new_conv = hf_qwen3_5._causal_conv_prefill(
            qkv, conv_state, attn._spyre_conv_taps, attn._spyre_conv_shift_matrices
        )
        conv_output = conv_output.to("cpu")
    elif x.device.type == "cpu":
        history = torch.cat((conv_state, qkv), dim=-1)
        weight = torch.cat(attn._spyre_conv_taps_cpu, dim=-1).reshape(
            attn.conv_dim, 1, -1
        )
        conv_output = F.silu(
            F.conv1d(history, weight, groups=attn.conv_dim)[..., -x.shape[1] :]
        )
        new_conv = history[..., -BLOCK_SIZE:]
    else:
        raise ValueError(f"Qwen4 prefill requires {BLOCK_SIZE}-token chunks")
    query, key, value = hf_qwen3_5._linear_split_inputs(attn, conv_output)
    query, key, value = hf_qwen3_5._linear_normalize_inputs(attn, query, key, value)
    core, new_recurrent = hf_qwen3_5._delta_recurrence(
        query,
        key,
        value,
        a,
        beta,
        recurrent_state,
        attn._spyre_a_log_cpu,
        attn._spyre_dt_bias_cpu,
    )
    conv_state.copy_(new_conv.to(conv_state.device, conv_state.dtype))
    recurrent_state.copy_(new_recurrent)
    return block.finish(z, core.to(z.device, z.dtype))


def _run_backbone_forward(
    model: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    backbone: Any = get_backbone(model)
    state: _RequestState = getattr(key_caches[-1], "_qwen4_state")
    indices = cache_index.to("cpu").long()
    expected_indices = torch.arange(
        state.next_position, state.next_position + input_ids.shape[1]
    )
    if not torch.equal(indices, expected_indices):
        raise ValueError(
            "Qwen4 cache updates must be contiguous; allocate fresh caches for a new request"
        )
    validity = query_validity_mask(attn_mask)
    state.validity.index_copy_(1, indices, validity.to("cpu", torch.long))
    state.next_position += input_ids.shape[1]
    counts = F.pad(state.validity[:, : state.next_position].cumsum(-1), (1, 0))
    x = embed_text_tokens(model, input_ids)
    freqs = model._spyre_rope(x, position_ids)
    cpu_rope = backbone.rotary_emb(x.to("cpu"), position_ids.to("cpu"))
    cfg: Any = text_config(model.config)
    eos = (
        cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    )
    ple_ids = input_ids.to("cpu").masked_fill(~validity.to("cpu").bool(), eos)
    x = x.repeat(1, 1, cfg.hc_count)
    blocks: list[_CompiledBlock] = model._spyre_compiled_blocks
    for index, (layer, block) in enumerate(zip(backbone.layers, blocks)):
        if layer.ple is not None:
            ple = layer.ple(
                x.to("cpu"), ple_ids, state.cache, conv_mask=validity.to("cpu")
            )
            x = x + ple.to(x.device, x.dtype)
        h, residual, injection = block.mix_attention(x)
        if layer.layer_type == "linear_attention":
            output = _linear_attention(
                block,
                layer.linear_attn,
                h,
                validity,
                key_caches[index],
                value_caches[index],
            )
        else:
            q, k, v, gate = block.project(h, freqs)
            assert block.update_cache is not None and block.attention is not None
            block.update_cache(
                k, v, key_caches[index], value_caches[index], cache_index
            )
            selected = layer.self_attn.indexer(
                h.to("cpu"), cpu_rope, counts, cache=state.cache
            ).long()
            selection = torch.zeros(
                input_ids.shape[0],
                input_ids.shape[1],
                key_caches[index].shape[2],
                dtype=torch.long,
            )
            selection.scatter_add_(-1, selected.clamp_min(0), (selected >= 0).long())
            mask = selection.bool().unsqueeze(1).to(attn_mask.device) & (attn_mask == 0)
            output = block.finish(
                block.attention(q, key_caches[index], value_caches[index], mask), gate
            )
        x = block.inject(residual, output, injection)
        h, residual, injection = block.mix_mlp(x)
        flattened = h.reshape(-1, cfg.hidden_size)
        if layer.mlp.gate.norm_topk_prob:
            weights, selected = hf_qwen3_5_moe._router_topk_cpu(
                flattened.to("cpu"), layer.mlp.gate.weight, cfg.num_experts_per_tok
            )
        else:
            _, weights, selected = layer.mlp.gate(flattened.to("cpu"))
        if input_ids.shape[1] == 1:
            weights = (
                weights[..., None].expand(-1, -1, BLOCK_SIZE).contiguous().to(h.device)
            )
            if h.device.type == "spyre":
                selected = selected.float()
            selected = (
                selected[..., None].expand(-1, -1, BLOCK_SIZE).contiguous().to(h.device)
            )
            routed = block.decode_experts(flattened, weights, selected)
        else:
            routing = (
                torch.zeros(flattened.shape[0], cfg.num_experts, dtype=h.dtype)
                .scatter(-1, selected, weights)
                .to(h.device)
            )
            experts: Any = layer.mlp.experts
            with named_moe_prefill_inputs(
                flattened, experts.gate_proj, experts.up_proj, experts.down_proj
            ):
                with optional_spyre_config_patch(
                    {"allow_all_ops_in_lx_planning": True}
                ):
                    routed = block.prefill_experts(flattened, routing)
        output = block.shared_expert(flattened, routed).reshape_as(h)
        x = block.inject(residual, output, injection)
    result: torch.Tensor = model._spyre_compiled_norm(x)
    return result


def _run_forward(
    model: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    hidden = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    output: torch.Tensor = run_lm_head(model, hidden)
    return output


def prepare_for_spyre(model: Any) -> None:
    """Prepare stock Qwen4 text weights in place; preserve CPU side modules."""
    cfg: Any = text_config(model.config)
    backbone: Any = get_backbone(model)
    if getattr(model, "_hf_device_mesh", None) is not None:
        raise SpyreUnsupportedModelError("Qwen4 tensor parallelism is not implemented")
    if cfg.head_dim // 2 < BLOCK_SIZE or cfg.hidden_act != "silu":
        raise SpyreUnsupportedModelError(
            "Qwen4 requires stick-aligned attention heads and SiLU experts"
        )
    if set(cfg.layer_types) - {
        "linear_attention",
        "indexed_attention",
        "full_attention",
    }:
        raise SpyreUnsupportedModelError("Unsupported Qwen4 layer types")
    if len(cfg.layer_types) != len(backbone.layers):
        raise ValueError("Qwen4 layer_types must contain one entry per decoder layer")
    model._spyre_rope = PrecomputedRotaryEmbedding(
        backbone.rotary_emb, padded_head_dim=cfg.head_dim
    )
    model._spyre_head_dim = cfg.head_dim
    model._spyre_cache_allocator = _allocate_caches
    model._spyre_prefill_chunk_size = BLOCK_SIZE
    model._spyre_q_projs = nn.ModuleList()
    model._spyre_gate_projs = nn.ModuleList()
    prepare_lm_head_for_spyre(model)
    rope_dim = int(
        (cfg.rope_parameters or {}).get("partial_rotary_factor", 1.0) * cfg.head_dim
    )
    permutation = (
        rope_dim_permutation(cfg.head_dim, rope_dim)
        if rope_dim != cfg.head_dim
        else None
    )
    model._spyre_cpu_submodules = [
        name
        for name, _ in model.named_modules()
        if name.endswith((".mlp.gate", ".ple", ".self_attn.indexer", ".rotary_emb"))
    ]
    blocks: list[_CompiledBlock] = []
    for layer in backbone.layers:
        _prepare_hyper_connection(layer.attn_hyper_connection)
        _prepare_hyper_connection(layer.mlp_hyper_connection)
        prepare_moe_expert_weights(layer.mlp.experts)
        q_proj: nn.Module | None = None
        gate_proj: nn.Module | None = None
        if layer.layer_type == "linear_attention":
            hf_qwen3_5._prepare_linear_attention_constants(layer.linear_attn)
        else:
            q_proj, gate_proj = hf_qwen3_5._prepare_attention_projections(
                model, layer, cfg.head_dim, permutation
            )
        blocks.append(_make_compiled_block(layer, q_proj, gate_proj, cfg.head_dim))
    model._spyre_compiled_blocks = blocks

    def final_mixer(x: torch.Tensor) -> torch.Tensor:
        return _mix_hyper_connection(x, backbone.hyper_connection_mixer)[0]

    model._spyre_compiled_norm = torch.compile(final_mixer, dynamic=False)
