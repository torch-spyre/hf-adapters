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

"""Spyre adapter for text-only Qwen3.5 MoE models.

The attention, Gated DeltaNet, cache, and model-forward implementations are
shared with the dense Qwen3.5 adapter. Prefill visits the experts selected by
the token block; decode gathers the experts selected for one token. Both paths
also evaluate the sigmoid-gated shared expert in each layer.
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeSparseMoeBlock,
)

from hf_adapters import hf_qwen3_5

from hf_adapters._qwen_commons import (  # isort: skip
    SPYRE_TP_CPU_STAGED_MODULES as SPYRE_TP_CPU_STAGED_MODULES,
    _decode_routed_experts,
    _prepare_attention_projections,
    _reduce_expert_output_fp32,
    _rms_norm,
    _router_topk_cpu as _router_topk_cpu,
    _shared_expert,
)
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    apply_rope_matmul,
    kv_cache_update,
    moe_prefill_all_experts,
    prepare_moe_expert_weights,
    text_config,
)
from hf_adapters.hf_qwen3_5 import (
    _make_linear_attention_block as _make_dense_linear_attention_block,
)
from hf_adapters.hf_qwen3_5 import (
    _prepare_linear_attention_constants,
    _setup_qwen3_5_text_decoder,
)

_run_backbone_forward = hf_qwen3_5._run_backbone_forward
_run_forward = hf_qwen3_5._run_forward


def spyre_tp_replicated_linear_modules(model: Any, tp_size: int) -> set[str]:
    """Replicate dense branches; only routed experts are sharded and reduced."""
    del tp_size
    return {
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and (
            ".mlp.shared_expert." in name
            or ".self_attn." in name
            or ".linear_attn." in name
        )
    }


def _route_on_cpu(
    x: torch.Tensor, mlp: Qwen3_5MoeSparseMoeBlock, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use one routing decision for every shard of a tensor-parallel expert.

    Replicated activations can differ slightly across devices. Near a top-k
    boundary, independent routing can select different experts, making the
    subsequent sum combine unrelated expert shards. The first rank in the
    experts' mesh chooses both indices and weights; the existing CPU/Gloo
    backend broadcasts them before prefill or decode returns to Spyre.
    """
    mesh: DeviceMesh | None = getattr(mlp.experts, "_hf_device_mesh", None)
    if mesh is None or mesh.size() == 1:
        return _router_topk_cpu(x.to("cpu"), mlp.gate.weight, top_k)

    group: dist.ProcessGroup = mesh.get_group()
    if dist.get_rank(group) == 0:
        weights, expert_indices = _router_topk_cpu(x.to("cpu"), mlp.gate.weight, top_k)
    else:
        weights = torch.empty((x.shape[0], top_k), dtype=x.dtype, device="cpu")
        expert_indices = torch.empty(
            (x.shape[0], top_k), dtype=torch.int64, device="cpu"
        )
    source = dist.get_global_rank(group, 0)
    dist.broadcast(weights, src=source, group=group)
    dist.broadcast(expert_indices, src=source, group=group)
    return weights, expert_indices


def _route_decode_on_cpu(
    x: torch.Tensor, mlp: Qwen3_5MoeSparseMoeBlock, top_k: int, stick_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    weights, expert_indices = _route_on_cpu(x, mlp, top_k)
    weights = weights[..., None].expand(-1, -1, stick_size).contiguous()
    return weights.to(x.device), expert_indices.to(x.device)


def _moe_prefill_routing(
    x: torch.Tensor, mlp: Qwen3_5MoeSparseMoeBlock, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack selected experts in ID order, with zero-weight bucket padding."""
    weights, selected = _route_on_cpu(x, mlp, top_k)
    active: torch.Tensor = selected.unique(sorted=True)
    width: int = min(
        ((active.numel() + 31) // 32) * 32,
        mlp.gate.weight.shape[0],
    )
    routing: torch.Tensor = weights.new_zeros((x.shape[0], width)).scatter_(
        1, torch.searchsorted(active, selected), weights
    )
    ids: torch.Tensor = F.pad(active, (0, width - active.numel()))[:, None]
    return routing.to(x.device), ids.to(x.device)


def _prefill_routed_experts(
    x: torch.Tensor,
    routing: torch.Tensor,
    ids: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Visit active experts without changing token rows or accumulation order."""
    if x.device.type == "cpu":
        active: torch.Tensor = ids[:, 0]
        output: torch.Tensor = moe_prefill_all_experts(
            x, routing[..., None], gate[active], up[active], down[active], "silu"
        )
        return output

    from torch_spyre._inductor.wsr import for_each_tile

    weights: torch.Tensor = routing.T.contiguous().unsqueeze(-1)

    def expert(
        acc: torch.Tensor, tiles: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, None]:
        rows, weight, idx, gate_pool, up_pool, down_pool = tiles
        selected: torch.Tensor = idx[:, 0]
        hidden: torch.Tensor = F.silu(torch.matmul(rows, gate_pool[selected]))
        hidden = hidden * torch.matmul(rows, up_pool[selected])
        output: torch.Tensor = (
            torch.matmul(hidden, down_pool[selected]) * weight
        ).squeeze(0)
        return acc + output, None

    # Keep indexed weight loads inside the loop and let Spyre plan the matmuls.
    result: torch.Tensor
    result, _ = for_each_tile(
        expert,
        (x, weights, ids, gate, up, down),
        dims=(None, 0, 0, None, None, None),
        tile_size=1,
        init=torch.zeros_like(x),
    )
    return result


def _make_prefill_routed(
    mlp: Any, top_k: int
) -> Callable[[torch.Tensor], torch.Tensor]:
    compiled: Callable[..., torch.Tensor] = torch.compile(
        _prefill_routed_experts, dynamic=False, fullgraph=True
    )
    experts: Any = mlp.experts

    def run(x: torch.Tensor) -> torch.Tensor:
        routing, ids = _moe_prefill_routing(x, mlp, top_k)
        output: torch.Tensor = compiled(
            x, routing, ids, experts.gate_proj, experts.up_proj, experts.down_proj
        )
        return output

    return run


def _normalize_ffn_input(
    residual: torch.Tensor, post_attention_norm: Any
) -> torch.Tensor:
    hidden_size = residual.shape[-1]
    return _rms_norm(residual, post_attention_norm).reshape(-1, hidden_size)


def _finish_ffn(
    residual: torch.Tensor,
    x: torch.Tensor,
    routed: torch.Tensor,
    mlp: Any,
    tp_group_name: str | None = None,
) -> torch.Tensor:
    shared = _shared_expert(x, mlp)
    routed = _reduce_expert_output_fp32(routed, tp_group_name)
    output = routed + shared
    return residual + output.to(residual.dtype).reshape_as(residual)


def _make_attention_block(
    layer: Any,
    q_proj: nn.Linear,
    gate_proj: nn.Linear,
    head_dim: int,
    top_k: int,
    stick_size: int,
    tp_group_name: str | None = None,
) -> tuple[Callable[..., Any], ...]:
    attn: Any = layer.self_attn
    input_norm: Any = layer.input_layernorm
    post_attention_norm: Any = layer.post_attention_layernorm
    mlp: Any = layer.mlp

    def project_forward(
        hidden_states: torch.Tensor, selected_freqs: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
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

    def update_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        updated: tuple[torch.Tensor, torch.Tensor] = kv_cache_update(
            key, value, key_cache, value_cache, cache_index
        )
        return updated

    def attention_forward(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(
            query,
            key_cache,
            value_cache,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=attn.scaling,
            enable_gqa=True,
        )

    def finish_attention(
        residual: torch.Tensor, attention_output: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        batch_size, sequence_length = residual.shape[:2]
        h = attention_output.transpose(1, 2).reshape(batch_size, sequence_length, -1)
        projected: torch.Tensor = attn.o_proj(h * torch.sigmoid(gate))
        return residual + projected

    def normalize_ffn_input(hidden_states: torch.Tensor) -> torch.Tensor:
        return _normalize_ffn_input(hidden_states, post_attention_norm)

    prefill_routed = _make_prefill_routed(mlp, top_k)

    def decode_routed_experts(
        x: torch.Tensor, weights: torch.Tensor, expert_indices: torch.Tensor
    ) -> torch.Tensor:
        return _decode_routed_experts(
            x,
            weights,
            expert_indices,
            mlp,
            top_k,
            stick_size,
        )

    def finish_ffn(
        hidden_states: torch.Tensor, x: torch.Tensor, routed: torch.Tensor
    ) -> torch.Tensor:
        return _finish_ffn(hidden_states, x, routed, mlp, tp_group_name)

    compiled_normalize_prefill = torch.compile(normalize_ffn_input, dynamic=False)
    compiled_normalize_decode = torch.compile(normalize_ffn_input, dynamic=False)

    compiled_finish_prefill = torch.compile(finish_attention, dynamic=False)
    compiled_finish_decode = torch.compile(finish_attention, dynamic=False)
    compiled_decode_routed = torch.compile(
        decode_routed_experts, dynamic=False, fullgraph=True
    )
    compiled_finish_prefill_ffn = torch.compile(
        finish_ffn, dynamic=False, fullgraph=True
    )
    compiled_finish_decode_ffn = torch.compile(
        finish_ffn, dynamic=False, fullgraph=True
    )

    def finish_prefill(
        residual: torch.Tensor, attention_output: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = compiled_finish_prefill(residual, attention_output, gate)
        x = compiled_normalize_prefill(hidden_states)
        routed = prefill_routed(x)
        return compiled_finish_prefill_ffn(hidden_states, x, routed)

    def finish_decode(
        residual: torch.Tensor, attention_output: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = compiled_finish_decode(residual, attention_output, gate)
        x = compiled_normalize_decode(hidden_states)
        weights, expert_indices = _route_decode_on_cpu(x, mlp, top_k, stick_size)
        routed = compiled_decode_routed(x, weights, expert_indices)
        return compiled_finish_decode_ffn(hidden_states, x, routed)

    # Preserve the dense runner's eight-item tuple. The two finish entries are
    # lightweight Python dispatchers over separate compiled attention and MoE
    # stages, so the MoE is no longer fused into the attention graph.
    return (
        torch.compile(project_forward, dynamic=False),
        torch.compile(project_forward, dynamic=False),
        torch.compile(update_cache, dynamic=False),
        torch.compile(update_cache, dynamic=False),
        torch.compile(attention_forward, dynamic=False),
        torch.compile(attention_forward, dynamic=False),
        finish_prefill,
        finish_decode,
    )


def _make_linear_attention_block(
    layer: Any, top_k: int, stick_size: int, tp_group_name: str | None = None
) -> tuple[Callable[..., Any], ...]:
    """Reuse dense's mixer protocol and replace its FFN with routed experts."""
    dense_block = _make_dense_linear_attention_block(layer)
    post_attention_norm: Any = layer.post_attention_layernorm
    mlp: Any = layer.mlp

    def normalize_ffn_input(hidden_states: torch.Tensor) -> torch.Tensor:
        return _normalize_ffn_input(hidden_states, post_attention_norm)

    prefill_routed = _make_prefill_routed(mlp, top_k)

    def decode_routed_experts(
        x: torch.Tensor, weights: torch.Tensor, expert_indices: torch.Tensor
    ) -> torch.Tensor:
        return _decode_routed_experts(
            x,
            weights,
            expert_indices,
            mlp,
            top_k,
            stick_size,
        )

    def finish_ffn(
        hidden_states: torch.Tensor, x: torch.Tensor, routed: torch.Tensor
    ) -> torch.Tensor:
        return _finish_ffn(hidden_states, x, routed, mlp, tp_group_name)

    compiled_normalize_prefill = torch.compile(normalize_ffn_input, dynamic=False)
    compiled_normalize_decode = torch.compile(normalize_ffn_input, dynamic=False)
    compiled_decode_routed = torch.compile(
        decode_routed_experts, dynamic=False, fullgraph=True
    )
    compiled_finish_prefill_ffn = torch.compile(
        finish_ffn, dynamic=False, fullgraph=True
    )
    compiled_finish_decode_ffn = torch.compile(
        finish_ffn, dynamic=False, fullgraph=True
    )

    def finish_prefill(hidden_states: torch.Tensor) -> torch.Tensor:
        x = compiled_normalize_prefill(hidden_states)
        routed = prefill_routed(x)
        return compiled_finish_prefill_ffn(hidden_states, x, routed)

    def finish_decode(hidden_states: torch.Tensor) -> torch.Tensor:
        x = compiled_normalize_decode(hidden_states)
        weights, expert_indices = _route_decode_on_cpu(x, mlp, top_k, stick_size)
        routed = compiled_decode_routed(x, weights, expert_indices)
        return compiled_finish_decode_ffn(hidden_states, x, routed)

    return (*dense_block[:-2], finish_prefill, finish_decode)


def prepare_for_spyre(model: Any) -> None:
    """Prepare a text-only Qwen3.5 MoE causal LM for Spyre in place."""
    cfg = text_config(model.config)
    if not 0 < cfg.num_experts_per_tok <= cfg.num_experts:
        raise ValueError(
            "num_experts_per_tok must be positive and no greater than num_experts"
        )

    cfg, backbone, rope_permutation = _setup_qwen3_5_text_decoder(model)
    # Keep the small router projections on CPU. Each layer crosses an explicit
    # graph boundary for exact fp32-softmax/top-k routing, then sends only the
    # selected indices and normalized weights back to Spyre.
    model._spyre_cpu_submodules = [
        name for name, _ in model.named_modules() if name.endswith(".mlp.gate")
    ]

    try:
        from torch_spyre._C import get_elem_in_stick

        stick_size = get_elem_in_stick(next(model.parameters()).dtype)
    except ImportError:
        stick_size = BLOCK_SIZE

    compiled_blocks: list[tuple[Callable[..., Any], ...]] = []
    for layer_type, layer in zip(cfg.layer_types, backbone.layers):
        mlp: Any = layer.mlp
        expert_mesh = getattr(mlp.experts, "_hf_device_mesh", None)
        tp_group_name = (
            expert_mesh.get_group().group_name if expert_mesh is not None else None
        )
        prepare_moe_expert_weights(mlp.experts)

        if layer_type == "full_attention":
            query_projection, gate_projection = _prepare_attention_projections(
                model, layer, cfg.head_dim, rope_permutation
            )
            compiled_blocks.append(
                _make_attention_block(
                    layer,
                    query_projection,
                    gate_projection,
                    cfg.head_dim,
                    int(cfg.num_experts_per_tok),
                    stick_size,
                    tp_group_name,
                )
            )
        else:
            _prepare_linear_attention_constants(layer.linear_attn)
            compiled_blocks.append(
                _make_linear_attention_block(
                    layer,
                    int(cfg.num_experts_per_tok),
                    stick_size,
                    tp_group_name,
                )
            )

    model._spyre_compiled_blocks = compiled_blocks
