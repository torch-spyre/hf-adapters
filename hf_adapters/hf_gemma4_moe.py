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

"""Spyre adapter for the sparse Gemma 4 MoE causal LM.

The attention path comes from :mod:`hf_gemma4`. Prefill routes tokens before
evaluating every expert; single-token decode gathers only the selected experts.
Both paths share one device-resident expert-weight set.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_adapters import hf_common
from hf_adapters._gemma_commons import (
    SPYRE_TP_CPU_STAGED_MODULES,
    Gemma4Attention,
    gemma4_backbone,
    gemma4_rms_norm,
    spyre_tp_grouped_colwise_modules,
)
from hf_adapters.hf_common import (
    configure_sparse_moe,
    moe_decode_selected_experts,
    moe_prefill_all_experts,
    moe_prefill_compile_options,
    moe_topk,
    named_moe_prefill_inputs,
    optional_spyre_config_patch,
    prepare_moe_expert_weights,
    text_config,
)
from hf_adapters.hf_gemma4 import (
    _run_backbone_forward,
    _run_forward,
    _setup_gemma4_text_decoder,
)
from hf_adapters.spyre_tensor_parallel import spyre_compiled_all_reduce
from hf_adapters.swa_attention import allocate_swa_caches

# The loader discovers TP policies on the selected adapter module.
__all__ = [
    "SPYRE_TP_CPU_STAGED_MODULES",
    "prepare_for_spyre",
    "prepare_text_decoder_for_spyre",
    "_run_forward",
    "_run_backbone_forward",
    "spyre_tp_grouped_colwise_modules",
]


def _router_probs(x, weight, scale, root_size, eps):
    x = gemma4_rms_norm(x, None, eps)
    return torch.softmax(F.linear(x * scale * root_size, weight), dim=-1)


def _compiled_moe_loop_region(
    x_router,
    x_expert,
    router_proj_w,
    router_scale,
    router_scalar_root_size,
    per_expert_scale_stick,
    gate_dev,
    up_dev,
    down_dev,
    top_k,
    tile,
    stick_size,
    eps,
    decode_chunks=1,
    chunk_scale=None,
    chunk_offsets=None,
):
    """Run routed decode on single-token slices; gather cannot lower packed top-k rows."""

    def decode_token(router_input, expert_input):
        probs = _router_probs(
            router_input,
            router_proj_w,
            router_scale,
            router_scalar_root_size,
            eps,
        )
        weights, expert_indices = moe_topk(probs, top_k)
        weights = weights / weights.sum(-1, keepdim=True)
        return moe_decode_selected_experts(
            expert_input,
            weights,
            expert_indices,
            gate_dev,
            up_dev,
            down_dev,
            top_k,
            tile,
            stick_size,
            "gelu_tanh",
            per_expert_scale_stick=per_expert_scale_stick,
            decode_chunks=decode_chunks,
            chunk_scale=chunk_scale,
            chunk_offsets=chunk_offsets,
        )

    if x_router.shape[0] == 1:
        return decode_token(x_router, x_expert)
    # Top-k produces [tokens, top_k] with sub-stick rows. Flattening and
    # widening them together creates floor(row/top_k) stick coordinates that
    # Spyre cannot lower. Slice the stick-aligned hidden rows first, then let
    # each token's routed gather compile as a single-token region.
    return torch.cat(
        [
            decode_token(x_router[token : token + 1], x_expert[token : token + 1])
            for token in range(x_router.shape[0])
        ],
        dim=0,
    )


def _moe_route_persistent_packed(
    x_router,
    router_proj_w,
    router_scale,
    router_scalar_root_size,
    per_expert_scale,
    top_k,
    stick_size,
    eps,
    route_identity,
    dense=False,
    return_selected=False,
):
    """Compute packed prefill routing weights on device."""
    probs = _router_probs(
        x_router,
        router_proj_w,
        router_scale,
        router_scalar_root_size,
        eps,
    )
    _, selected = moe_topk(probs, top_k)
    weights = torch.ops.spyre.keep_by_index(probs, selected, -1, 0.0)
    weights = weights / weights.sum(-1, keepdim=True)
    weights = weights * per_expert_scale

    if return_selected:
        return weights, selected
    if dense:
        return weights
    # ReLU materializes the expansion; the identity BMM puts it on a stick.
    packed = torch.relu(weights.unsqueeze(-1).expand(-1, -1, stick_size))
    return packed @ route_identity


class Gemma4MoEBlock(nn.Module):
    """Gemma 4 decoder block with parallel dense and sparse FFNs."""

    # Set by hf_common.configure_sparse_moe from SPYRE_MOE_IMPL.
    _sparse_prefill: bool
    _sparse_decode: bool
    _sparse_min_tokens: int

    def __init__(
        self,
        layer: Any,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        is_kv_eq_v: bool,
        moe_k: int,
        stick_size: int,
        is_sliding: bool = False,
        window_size: int | None = None,
        swa_mode: str | None = None,
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn = Gemma4Attention(
            layer.self_attn,
            num_q_heads,
            num_kv_heads,
            head_dim,
            is_kv_eq_v,
            is_sliding=is_sliding,
            window_size=window_size,
            swa_mode=swa_mode,
            is_causal=is_causal,
        )
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.post_feedforward_layernorm = layer.post_feedforward_layernorm
        self.experts = layer.experts
        self._tp_device_mesh = getattr(self.experts, "_hf_device_mesh", None)
        self._tp_group_name = (
            self._tp_device_mesh.get_group().group_name
            if self._tp_device_mesh is not None
            else None
        )
        self.router = layer.router
        self.post_feedforward_layernorm_1 = layer.post_feedforward_layernorm_1
        self.pre_feedforward_layernorm_2 = layer.pre_feedforward_layernorm_2
        self.post_feedforward_layernorm_2 = layer.post_feedforward_layernorm_2
        self.register_buffer(
            "layer_scalar",
            layer.layer_scalar,
            persistent="layer_scalar" not in layer._non_persistent_buffers_set,
        )
        self._moe_k = moe_k
        self._stick_size = stick_size
        self._moe_rms_eps = self.router.eps
        configure_sparse_moe(self, self.experts, moe_k)
        decode_forward = (
            self._full_tp_decode_forward
            if self._tp_device_mesh is not None
            else self._full_decode_forward
        )
        prefill_ffn = (
            self._tp_prefill_ffn
            if self._tp_device_mesh is not None
            else self._prefill_ffn
        )
        self._compiled_decode = torch.compile(
            decode_forward, dynamic=False, fullgraph=True
        )
        self._compiled_prefill_attn = torch.compile(
            self._attn_forward, dynamic=False, fullgraph=True
        )
        self._compiled_prefill_ffn = torch.compile(
            prefill_ffn, dynamic=False, fullgraph=True
        )
        self.train(layer.training)

    def _attn_forward(
        self,
        hidden_states: torch.Tensor,
        selected_freqs: torch.Tensor,
        attn_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        hidden_states = gemma4_rms_norm(
            hidden_states,
            self.input_layernorm.weight,
            self.input_layernorm.variance_epsilon,
        )
        attn_out, key_cache, value_cache = self.self_attn(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        hidden_states = residual + gemma4_rms_norm(
            attn_out,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
        )
        return hidden_states, key_cache, value_cache

    def _dense_forward(self, residual: torch.Tensor) -> torch.Tensor:
        dense_input = gemma4_rms_norm(
            residual,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm.variance_epsilon,
        )
        return gemma4_rms_norm(
            self.mlp(dense_input),
            self.post_feedforward_layernorm_1.weight,
            self.post_feedforward_layernorm_1.variance_epsilon,
        )

    def _full_decode_forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
        layer_scalar,
    ):
        hidden_states, key_cache, value_cache = self._attn_forward(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        return self._decode_ffn(hidden_states, layer_scalar), key_cache, value_cache

    def _decode_ffn(self, residual, layer_scalar):
        dense_out, moe_out = self._decode_ffn_local(residual)
        return self._finish_ffn(residual, dense_out, moe_out, layer_scalar)

    def _tp_decode_ffn(self, residual, layer_scalar):
        dense_out, moe_out = self._decode_ffn_local(residual)
        moe_out = spyre_compiled_all_reduce(moe_out, self._tp_group_name)
        return self._finish_ffn(residual, dense_out, moe_out, layer_scalar)

    def _full_tp_decode_forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
        layer_scalar,
    ):
        hidden_states, key_cache, value_cache = self._attn_forward(
            hidden_states,
            selected_freqs,
            attn_mask,
            key_cache,
            value_cache,
            cache_index,
        )
        hidden_states = self._tp_decode_ffn(hidden_states, layer_scalar)
        return hidden_states, key_cache, value_cache

    def _decode_ffn_local(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_size = residual.shape[-1]
        dense_out = self._dense_forward(residual)
        router_input = residual.reshape(-1, hidden_size)
        expert_input = gemma4_rms_norm(
            router_input,
            self.pre_feedforward_layernorm_2.weight,
            self.pre_feedforward_layernorm_2.variance_epsilon,
        )
        experts = self.experts
        router = self.router
        if self._sparse_decode:
            from hf_adapters.sparse_moe import sparse_decode, sparse_decode_chunked

            route = _moe_route_persistent_packed(
                router_input,
                router.proj.weight,
                router.scale,
                router.scalar_root_size,
                router.per_expert_scale,
                self._moe_k,
                self._stick_size,
                self._moe_rms_eps,
                router.route_identity,
                dense=True,
            )
            if hasattr(experts, "sparse_decode_gate"):
                moe_out = sparse_decode_chunked(
                    expert_input,
                    route,
                    experts.sparse_decode_gate,
                    experts.sparse_decode_up,
                    experts.sparse_decode_down,
                    self._moe_expert_ids,
                    experts.sparse_decode_chunks,
                    "gelu_tanh",
                )
            else:
                moe_out = sparse_decode(
                    expert_input,
                    route,
                    experts.gate_proj,
                    experts.up_proj,
                    experts.down_proj,
                    self._moe_expert_ids,
                    "gelu_tanh",
                )
            return dense_out, moe_out.to(expert_input.dtype)
        moe_out = _compiled_moe_loop_region(
            router_input,
            expert_input,
            router.proj.weight,
            router.scale,
            router.scalar_root_size,
            router.per_expert_scale_stick,
            experts.decode_gate_proj,
            experts.decode_up_proj,
            experts.decode_down_proj,
            self._moe_k,
            32,
            self._stick_size,
            self._moe_rms_eps,
            self._decode_chunks,
            experts.decode_chunk_scale,
            experts.decode_chunk_offsets,
        )
        moe_out = moe_out.to(expert_input.dtype)
        return dense_out, moe_out

    def _finish_ffn(
        self,
        residual: torch.Tensor,
        dense_out: torch.Tensor,
        moe_out: torch.Tensor,
        layer_scalar: torch.Tensor,
    ) -> torch.Tensor:
        moe_out = gemma4_rms_norm(
            moe_out.reshape_as(residual),
            self.post_feedforward_layernorm_2.weight,
            self.post_feedforward_layernorm_2.variance_epsilon,
        )
        ffn_out = gemma4_rms_norm(
            dense_out + moe_out,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.variance_epsilon,
        )
        return (residual + ffn_out) * layer_scalar

    def _prefill_ffn(self, residual, layer_scalar):
        dense_out, moe_out = self._prefill_ffn_local(residual)
        return self._finish_ffn(residual, dense_out, moe_out, layer_scalar)

    def _tp_prefill_ffn(self, residual, layer_scalar):
        dense_out, moe_out = self._prefill_ffn_local(residual)
        moe_out = spyre_compiled_all_reduce(moe_out, self._tp_group_name)
        return self._finish_ffn(residual, dense_out, moe_out, layer_scalar)

    def _prefill_ffn_local(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        router_input = residual.reshape(-1, residual.shape[-1])
        dense_out = self._dense_forward(residual)
        expert_input = gemma4_rms_norm(
            router_input,
            self.pre_feedforward_layernorm_2.weight,
            self.pre_feedforward_layernorm_2.variance_epsilon,
        )
        router = self.router
        sparse = (
            self._sparse_prefill and router_input.shape[0] >= self._sparse_min_tokens
        )
        routing_weight = _moe_route_persistent_packed(
            router_input,
            router.proj.weight,
            router.scale,
            router.scalar_root_size,
            router.per_expert_scale,
            self._moe_k,
            self._stick_size,
            self._moe_rms_eps,
            router.route_identity,
            dense=sparse,
            return_selected=sparse,
        )
        experts = self.experts
        if sparse:
            from hf_adapters.sparse_moe import (
                sparse_prefill,
                sparse_prefill_granularity,
            )

            routing_weight, selected = routing_weight
            moe_out = sparse_prefill(
                expert_input,
                routing_weight,
                experts.gate_proj,
                experts.up_proj,
                experts.down_proj,
                self._moe_token_ids,
                "gelu_tanh",
                granularity=sparse_prefill_granularity(expert_input.shape[0]),
                top_k=self._moe_k,
                selected_experts=selected,
                expert_ids=self._moe_expert_ids,
            )
            return dense_out, moe_out.to(residual.dtype)
        moe_out = moe_prefill_all_experts(
            expert_input,
            routing_weight[..., :1],
            experts.gate_proj,
            experts.up_proj,
            experts.down_proj,
            "gelu_tanh",
        )
        moe_out = moe_out.to(residual.dtype)
        return dense_out, moe_out

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
        layer_scalar,
    ):
        if hidden_states.shape[1] > 1:
            hidden_states, key_cache, value_cache = self._compiled_prefill_attn(
                hidden_states,
                selected_freqs,
                attn_mask,
                key_cache,
                value_cache,
                cache_index,
            )
            experts = self.experts
            with named_moe_prefill_inputs(
                hidden_states,
                experts.gate_proj,
                experts.up_proj,
                experts.down_proj,
            ):
                with optional_spyre_config_patch(
                    moe_prefill_compile_options(self, hidden_states)
                ):
                    hidden_states = self._compiled_prefill_ffn(
                        hidden_states, layer_scalar
                    )
        else:
            hidden_states, key_cache, value_cache = self._compiled_decode(
                hidden_states,
                selected_freqs,
                attn_mask,
                key_cache,
                value_cache,
                cache_index,
                layer_scalar,
            )

        return hidden_states, key_cache, value_cache


def prepare_text_decoder_for_spyre(model):
    """Prepare only the Gemma 4 MoE text decoder for Spyre in place."""
    from torch_spyre._C import get_elem_in_stick
    from torch_spyre.model_utils import dma_moe_per_expert_scale_to_spyre

    backbone = gemma4_backbone(model)
    cfg = text_config(model.config)
    stick_size = get_elem_in_stick(torch.float16)

    assert getattr(cfg, "enable_moe_block", False), (
        "hf_gemma4_moe requires an MoE checkpoint (enable_moe_block=True); "
        "use hf_gemma4 for the dense variants."
    )
    moe_k = int(cfg.top_k_experts)
    num_q_heads, kv_shapes, kv_equals_v = _setup_gemma4_text_decoder(
        model, allow_moe=True
    )
    if not hasattr(model, "_spyre_swa_mode"):
        model._spyre_swa_mode = "anchored"
    if not hasattr(model, "_spyre_swa_is_causal"):
        model._spyre_swa_is_causal = True
    if model._spyre_swa_mode == "anchored":
        model._spyre_cache_allocator = allocate_swa_caches

    blocks = []
    for i, layer in enumerate(list(backbone.layers)):
        block = Gemma4MoEBlock(
            layer,
            num_q_heads[i],
            kv_shapes[i][0],
            kv_shapes[i][1],
            kv_equals_v[i],
            moe_k,
            stick_size,
            is_sliding=cfg.layer_types[i] == "sliding_attention",
            window_size=cfg.sliding_window,
            swa_mode=model._spyre_swa_mode,
            is_causal=model._spyre_swa_is_causal,
        )
        # Under TP this parameter was loaded directly on Spyre.  Widening the
        # per-expert scalar to one stick is intentionally a host operation.
        expert_scale = block.router.per_expert_scale.detach().cpu()
        block.router.route_identity = torch.eye(
            stick_size, dtype=expert_scale.dtype
        ).to(hf_common.DEVICE)
        if str(hf_common.DEVICE).startswith("spyre"):
            block.router.per_expert_scale_stick = dma_moe_per_expert_scale_to_spyre(
                expert_scale
            )
        else:
            block.router.per_expert_scale_stick = (
                expert_scale[:, None].expand(-1, stick_size).contiguous()
            )
        hidden_size = block.experts.gate_up_proj.shape[-1]
        # Derived from core count (SPYRE_MOE_CHUNKS overrides); 1 keeps the
        # whole-expert for_each_tile path instead of chunked gather.
        decode_chunks = hf_common.derive_moe_chunks(hidden_size, moe_k, stick_size)
        prepare_moe_expert_weights(
            block.experts, pad_to_multiple=stick_size, decode_chunks=decode_chunks
        )
        block._decode_chunks = decode_chunks
        backbone.layers[i] = block
        blocks.append(block)

    model._spyre_compiled_blocks = blocks


def prepare_for_spyre(model):
    """Prepare a Gemma 4 MoE causal LM for Spyre in place."""
    prepare_text_decoder_for_spyre(model)
