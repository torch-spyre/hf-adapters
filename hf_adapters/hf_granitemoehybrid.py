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

"""
HuggingFace Transformers adapter for Granite 4.0 dense models on Spyre.

The attention-only checkpoints use Granite's RoPE backbone. Dense 4.0-H
checkpoints interleave NoPE attention with single-group Mamba-2 layers.
Each Mamba layer stores convolution history and a recurrent state in the
two cache slots used for keys and values by attention layers.

Differences from Granite 3.3:
- Fused input_linear (gate+up) and output_linear MLP
- ``shared_intermediate_size`` config field
- Same multipliers (embedding, residual, attention, logits)

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    # Base variant
    model = AutoSpyreModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-1b-base")
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-1b-base")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)

    # Instruct variant
    model = AutoSpyreModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-1b")
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-1b")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_adapters import _mamba2, _qwen_commons, hf_common, hf_granite
from hf_adapters.hf_common import (
    apply_rope_matmul,
    get_backbone,
    kv_cache_update,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    split_fused_linear,
)


def _allocate_caches(model, batch_size, max_cache_len, dtype, device):
    keys, values = [], []
    for layer in get_backbone(model).layers:
        if layer.mamba is not None:
            key, value = _mamba2.allocate_state(layer.mamba, batch_size, dtype, device)
        else:
            attn = layer.self_attn
            heads = attn.k_proj.weight.shape[0] // attn.head_dim
            shape = (batch_size, heads, max_cache_len, attn.head_dim, dtype, device)
            key = hf_common.allocate_kv_cache_tensor(*shape)
            value = hf_common.allocate_kv_cache_tensor(*shape)
        keys.append(key)
        values.append(value)
    return keys, values


def _run_backbone_forward(
    model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
):
    if not model._spyre_has_mamba:
        return hf_granite._run_backbone_forward(
            model,
            input_ids,
            position_ids,
            attn_mask,
            key_caches,
            value_caches,
            cache_index,
        )
    backbone = get_backbone(model)
    h, mask = model._spyre_prepare_inputs(input_ids, attn_mask)
    h = hf_common.to_default_device_layout(h)
    for i, layer in enumerate(backbone.layers):
        block = model._spyre_compiled_blocks[i]
        if layer.mamba is None:
            h, key_caches[i], value_caches[i] = block(
                h, None, attn_mask, key_caches[i], value_caches[i], cache_index
            )
        else:
            project, finish, decode = block
            if h.shape[1] == 1:
                h = decode(h, mask, key_caches[i], value_caches[i])
            else:
                projected, valid = project(h, mask)
                output = _mamba2.run_scan(
                    layer.mamba, projected, valid, key_caches[i], value_caches[i]
                )
                h = finish(h, projected, output)
    return backbone.norm(h)


def _run_forward(
    model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
):
    h = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    return hf_common.run_lm_head(model, h)


def _make_compiled_block(
    layer: Any, res_mult: float, gate_proj: nn.Linear, up_proj: nn.Linear
) -> (
    Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    | tuple[
        Callable[..., tuple[torch.Tensor, torch.Tensor]],
        Callable[..., torch.Tensor],
        Callable[..., torch.Tensor],
    ]
):
    """Compiled block for Granite 4.0 dense: split MLP, multipliers."""
    input_ln = layer.input_layernorm
    post_attn_ln = layer.post_attention_layernorm
    down_proj = layer.shared_mlp.output_linear
    act_fn = layer.shared_mlp.activation

    def mlp(h):
        hidden = post_attn_ln(h)
        return h + down_proj(act_fn(gate_proj(hidden)) * up_proj(hidden)) * res_mult

    if layer.mamba is not None:
        mixer = layer.mamba
        _mamba2.prepare_mixer(mixer, hf_common.DEVICE)

        def project(h, mask):
            valid = mask.unsqueeze(-1)
            dtype = _qwen_commons.core_dtype(h.dtype)
            return mixer.in_proj(input_ln(h) * valid).to(dtype), valid.to(dtype)

        def finish(h, projected, output):
            gate = projected[:, :, : mixer.intermediate_size]
            mixed = mixer.norm(output, gate).to(h.dtype)
            return mlp(h + mixer.out_proj(mixed) * res_mult)

        def decode(h, mask, history, state):
            # Keep both cache writes in the graph. Eager copy_ dispatches
            # two additional Spyre jobs per Mamba layer on every token.
            projected, valid = project(h, mask)
            output, new_history, new_state = _mamba2.token_step(
                projected, valid, history, state, *mixer._spyre_constants
            )
            history.copy_(new_history)
            state.copy_(new_state)
            return finish(h, projected, output)

        return (
            torch.compile(project, dynamic=False),
            torch.compile(finish, dynamic=False),
            torch.compile(decode, dynamic=False, fullgraph=True),
        )

    attn = layer.self_attn
    value_head_dim: int = getattr(attn, "v_head_dim", attn.head_dim)

    def block_forward(
        hidden_states: torch.Tensor,
        selected_freqs: torch.Tensor | None,
        attn_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        h = input_ln(hidden_states)

        bsz, seq_len, _ = h.shape
        q = attn.q_proj(h).view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(bsz, seq_len, -1, value_head_dim).transpose(1, 2)

        if selected_freqs is not None:
            q = apply_rope_matmul(q, selected_freqs)
            k = apply_rope_matmul(k, selected_freqs)

        key_cache, value_cache = kv_cache_update(
            k,
            v,
            key_cache,
            value_cache,
            cache_index,
        )

        attn_out = F.scaled_dot_product_attention(
            q,
            key_cache,
            value_cache,
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=attn.scaling,
            enable_gqa=True,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = attn.o_proj(attn_out)

        h = residual + attn_out * res_mult

        return mlp(h), key_cache, value_cache

    return torch.compile(block_forward, dynamic=False)


def prepare_for_spyre(model: Any) -> None:
    """Apply Spyre adaptations to Granite 4.0 dense model in-place."""
    cfg = model.config
    model._spyre_has_mamba = "linear_attention" in cfg.layer_types
    if model._spyre_has_mamba:
        if cfg.num_local_experts or cfg.position_embedding_type == "rope":
            raise hf_common.SpyreUnsupportedModelError(
                "Granite Mamba requires dense NoPE layers"
            )
        model._spyre_head_dim = cfg.hidden_size // cfg.num_attention_heads
        model._spyre_cache_allocator = _allocate_caches
        model._spyre_prefill_chunk_size = hf_common.BLOCK_SIZE
        backbone = get_backbone(model)

        def prepare_inputs(input_ids, attn_mask):
            h = hf_common.embed_and_scale_tokens(backbone, input_ids)
            return h, hf_common.query_validity_mask(attn_mask)

        model._spyre_prepare_inputs = torch.compile(
            prepare_inputs, dynamic=False, fullgraph=True
        )
        # Eager stock RMSNorm otherwise compiles eight individual Spyre
        # operations for each of the prefill and decode shapes.
        backbone.norm.compile(dynamic=False, fullgraph=True)
    else:
        prepare_rope_and_heads(model)
    logits_scaling = model.config.logits_scaling
    prepare_lm_head_for_spyre(
        model, logits_processor=lambda logits: logits / logits_scaling
    )

    res_mult = model.config.residual_multiplier

    # Split fused MLP weights and register as submodules so .to() moves them
    model._spyre_gate_projs = nn.ModuleList()
    model._spyre_up_projs = nn.ModuleList()
    for layer in get_backbone(model).layers:
        gate_proj, up_proj = split_fused_linear(layer.shared_mlp.input_linear.weight)
        model._spyre_gate_projs.append(gate_proj)
        model._spyre_up_projs.append(up_proj)

    model._spyre_compiled_blocks = [
        _make_compiled_block(layer, res_mult, gate, up)
        for layer, gate, up in zip(
            get_backbone(model).layers,
            model._spyre_gate_projs,
            model._spyre_up_projs,
        )
    ]
