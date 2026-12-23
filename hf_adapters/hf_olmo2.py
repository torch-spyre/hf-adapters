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
HuggingFace Transformers adapter for OLMo2 models on Spyre.

Covers model_type ``olmo2``: OLMo 2 7B.
Post-norm architecture (norm after attention/MLP, before residual add)
with Q/K RMSNorm applied to flattened projections before reshape.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained("allenai/OLMo-2-0425-1B")
    tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from hf_adapters.hf_common import (
    DenseAttention,
    apply_rope_matmul,
    compile_block,
    get_backbone,
    pad_flattened_qk_norm,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    rope_padded_head_dim,
    standard_gqa_backbone_forward,
    standard_gqa_forward,
    text_config,
)


def _make_compiled_block(layer, runtime=None):
    """Compiled block for OLMo2: post-norm + Q/K RMSNorm."""
    attn = layer.self_attn
    mlp = layer.mlp
    # OLMo2 is post-norm: norms applied after attention/MLP, before residual add
    post_attn_ln = layer.post_attention_layernorm
    post_ff_ln = layer.post_feedforward_layernorm
    q_norm = attn.q_norm
    k_norm = attn.k_norm
    v_head_dim = getattr(attn, "v_head_dim", attn.head_dim)
    attention = (
        DenseAttention(attn.scaling) if runtime is None else runtime.attention(attn)
    )

    def block_forward(
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        residual = hidden_states
        bsz, seq_len, _ = hidden_states.shape

        # Q/K norm on flattened projections, then reshape
        q = q_norm(attn.q_proj(hidden_states))
        k = k_norm(attn.k_proj(hidden_states))
        v = attn.v_proj(hidden_states)

        q = q.view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, -1, v_head_dim).transpose(1, 2)

        q = apply_rope_matmul(q, selected_freqs)
        k = apply_rope_matmul(k, selected_freqs)

        attn_out, key_cache, value_cache = attention(
            q, k, v, attn_mask, key_cache, value_cache, cache_index
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = attn.o_proj(attn_out)

        # Post-norm: norm after attention, before residual add
        h = residual + post_attn_ln(attn_out)

        residual = h
        h = residual + post_ff_ln(mlp(h))

        return h, key_cache, value_cache

    return compile_block(block_forward, runtime)


_run_forward = standard_gqa_forward
_run_backbone_forward = standard_gqa_backbone_forward


_supports_external_execution = True


def _pad_qk_norms(model: PreTrainedModel) -> None:
    """Widen the flattened Q/K norms when ``prepare_rope_and_heads`` padded heads."""
    cfg: PretrainedConfig = text_config(model.config)
    padded_head_dim: int | None = rope_padded_head_dim(cfg)
    if padded_head_dim is None:
        return
    orig_head_dim: int = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    for layer in get_backbone(model).layers:
        attn: nn.Module | torch.Tensor = layer.self_attn
        assert isinstance(attn, nn.Module)
        for norm in (attn.q_norm, attn.k_norm):
            assert isinstance(norm, nn.Module)
            pad_flattened_qk_norm(norm, orig_head_dim, padded_head_dim)


def prepare_for_spyre(model, *, runtime=None):
    """Apply Spyre adaptations to OLMo2 model in-place."""
    prepare_rope_and_heads(model)
    _pad_qk_norms(model)
    if runtime is None:
        prepare_lm_head_for_spyre(model)
    model._spyre_compiled_blocks = [
        _make_compiled_block(layer, runtime) for layer in get_backbone(model).layers
    ]
    model._spyre_compiled_norm = compile_block(get_backbone(model).norm, runtime)
