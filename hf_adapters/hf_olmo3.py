# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""OLMo 3: OLMo 2 blocks with per-layer-type RoPE and causal attention masks.

Sliding layers use default RoPE; full-attention layers use the checkpoint's
YaRN frequencies and attention scaling. KV caches retain the full history.
"""

from collections.abc import Callable

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM, Olmo3Model

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    InvFreqShim,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedModelError,
    add_causal_sliding_window_band,
    embed_text_tokens,
    get_backbone,
    prepare_lm_head_for_spyre,
    run_lm_head,
)
from hf_adapters.hf_olmo2 import _make_compiled_block

CompiledBlock = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


def _run_backbone_forward(
    model: Olmo3ForCausalLM | Olmo3Model,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    h: torch.Tensor = embed_text_tokens(model, input_ids)
    cfg: Olmo3Config = model.config
    assert cfg.layer_types is not None
    ropes: dict[str, PrecomputedRotaryEmbedding] = getattr(model, "_spyre_rope")
    freqs: dict[str, torch.Tensor] = {
        layer_type: rope(h, position_ids) for layer_type, rope in ropes.items()
    }
    masks: dict[str, torch.Tensor] = {"full_attention": attn_mask}
    if "sliding_attention" in ropes:
        # Masks use physical cache columns, which include left-padding slots.
        # RoPE position_ids instead start at zero for each real prompt.
        batch_size, seq_len = input_ids.shape
        query_coords = (torch.arange(seq_len)[None, :] + int(cache_index[0])).expand(
            batch_size, seq_len
        )
        masks["sliding_attention"] = add_causal_sliding_window_band(
            attn_mask, query_coords, cfg.sliding_window
        )

    blocks: list[CompiledBlock] = getattr(model, "_spyre_compiled_blocks")
    for i, compiled_block in enumerate(blocks):
        layer_type: str = cfg.layer_types[i]
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            freqs[layer_type],
            masks[layer_type],
            key_caches[i],
            value_caches[i],
            cache_index,
        )
    norm: Callable[[torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_compiled_norm"
    )
    h = norm(h)
    return h


def _run_forward(
    model: Olmo3ForCausalLM | Olmo3Model,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    h = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    logits: torch.Tensor = run_lm_head(model, h)
    return logits


def prepare_for_spyre(model: Olmo3ForCausalLM | Olmo3Model) -> None:
    """Prepare stock OLMo 3 modules, reusing OLMo 2's compiled block."""
    backbone: Olmo3Model = get_backbone(model)
    cfg: Olmo3Config = model.config
    assert cfg.layer_types is not None
    head_dim: int = cfg.hidden_size // cfg.num_attention_heads
    if head_dim % (2 * BLOCK_SIZE):
        # Padding flattened Q/K RMSNorm would change its normalization width.
        raise SpyreUnsupportedModelError(
            f"OLMo 3 head_dim={head_dim} must be a multiple of {2 * BLOCK_SIZE}"
        )
    q_proj: torch.nn.Linear = getattr(
        getattr(backbone.layers[0], "self_attn"), "q_proj"
    )
    setattr(
        model,
        "_spyre_decode_mask_num_heads",
        q_proj.out_features // head_dim,
    )
    ropes: dict[str, PrecomputedRotaryEmbedding] = {}
    for layer_type in set(cfg.layer_types):
        inv_freq: torch.Tensor = getattr(backbone.rotary_emb, f"{layer_type}_inv_freq")
        scaling: float = getattr(backbone.rotary_emb, f"{layer_type}_attention_scaling")
        ropes[layer_type] = PrecomputedRotaryEmbedding(InvFreqShim(inv_freq, scaling))
    setattr(model, "_spyre_rope", ropes)
    prepare_lm_head_for_spyre(model)
    blocks: list[CompiledBlock] = [
        _make_compiled_block(layer) for layer in backbone.layers
    ]
    setattr(model, "_spyre_compiled_blocks", blocks)
    setattr(model, "_spyre_compiled_norm", torch.compile(backbone.norm, dynamic=False))
