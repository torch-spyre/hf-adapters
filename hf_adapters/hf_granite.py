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
HuggingFace Transformers adapter for Granite 3.3 models on Spyre.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained(
        "/path/to/granite-3.3-8b-instruct")
    tokenizer = AutoTokenizer.from_pretrained("/path/to/granite-3.3-8b-instruct")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

from typing import Any

from hf_adapters.hf_common import (
    _SDPA_MAX_SEQUENCE_TILE_SIZE,
    compile_block,
    embed_text_tokens,
    get_backbone,
    padded_attention_stays_on_host,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
    text_config,
)

#: Opt in to ``load_model_common(direct_to_device=True)``; see ``hf_llama`` for
#: the reasoning and ``spyre_direct_load`` for the mechanism.
SPYRE_SUPPORTS_DIRECT_LOAD = True

#: ``prepare_lm_head_for_spyre`` pads the head on the host; see ``hf_llama``.
SPYRE_DIRECT_HOST_MODULES = ("lm_head",)

#: ``prepare_rope_and_heads`` pads attention on the host for granite-3.3-2b's
#: head dim of 64; see ``hf_llama``.
spyre_direct_stays_on_host = padded_attention_stays_on_host


def _run_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Granite 3.3 backbone: embedding * multiplier, blocks, norm."""
    h = embed_text_tokens(model, input_ids)

    selected_freqs = model._spyre_rope(h, position_ids)

    for i, compiled_block in enumerate(model._spyre_compiled_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            selected_freqs,
            attn_mask,
            key_caches[i],
            value_caches[i],
            cache_index,
        )

    h = model._spyre_compiled_norm(h)
    return h


def _run_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Granite 3.3 causal-LM forward: backbone + head / scaling."""
    h = _run_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    return run_lm_head(model, h)


_supports_external_execution = True


def prepare_for_spyre(model: Any, *, runtime: Any = None) -> None:
    """Prepare Granite in-place with optional external attention execution.

    The serving path prepares only the backbone. Its caller owns the LM head,
    KV cache, and the timing of compilation after device placement. Native
    single-device SDPA can keep 64-wide values alongside 128-wide queries/keys.
    """
    cfg = text_config(model.config)
    head_dim = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    tensor_parallel = (getattr(model, "tp_size", None) or 1) > 1
    prepare_rope_and_heads(
        model,
        keep_value_head_dim=head_dim == 64 and runtime is None and not tensor_parallel,
    )
    logits_scaling = cfg.logits_scaling
    if runtime is None:
        prepare_lm_head_for_spyre(
            model, logits_processor=lambda logits: logits / logits_scaling
        )
    else:
        runtime.logits_scale = 1.0 / logits_scaling
    backbone = get_backbone(model)
    model._spyre_compiled_blocks = prepare_standard_gqa_blocks(
        backbone.layers, True, runtime
    )
    model._spyre_compiled_norm = compile_block(backbone.norm, runtime)
    model._spyre_prefill_chunk_size = _SDPA_MAX_SEQUENCE_TILE_SIZE
