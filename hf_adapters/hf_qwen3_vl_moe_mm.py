"""Qwen3-VL MoE image-to-text with a stock CPU vision tower."""

from collections.abc import Callable
from functools import partial

import torch
from transformers import Qwen3VLMoeForConditionalGeneration
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeTextDecoderLayer,
    Qwen3VLMoeTextSparseMoeBlock,
)

from hf_adapters import _qwen_vision, hf_common
from hf_adapters._qwen_commons import (
    _decode_routed_experts,
    _route_decode_on_cpu,
)
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DenseAttention,
    prepare_lm_head_for_spyre,
    prepare_moe_expert_weights,
    project_standard_gqa,
)
from hf_adapters.hf_qwen3_5_moe import _make_prefill_routed

_GENERATION_INPUT_NAMES = _qwen_vision._GENERATION_INPUT_NAMES
_GENERATION_REQUIRED_INPUT_NAMES = _qwen_vision._GENERATION_REQUIRED_INPUT_NAMES
_GENERATION_TOKEN_ALIGNED_INPUTS = _qwen_vision._GENERATION_TOKEN_ALIGNED_INPUTS
_preserve_cpu_dtypes = True

Block = Callable[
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


def _make_block(
    layer: Qwen3VLMoeTextDecoderLayer,
    mlp: Qwen3VLMoeTextSparseMoeBlock,
    *,
    on_spyre: bool,
) -> Block:
    attn = layer.self_attn
    attention = DenseAttention(attn.scaling)

    def self_attention(
        hidden: torch.Tensor,
        rotations: torch.Tensor,
        mask: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed: torch.Tensor = layer.input_layernorm(hidden)
        query, key, value = project_standard_gqa(attn, normed, rotations)
        output, keys, values = attention(
            query, key, value, mask, keys, values, cache_index
        )
        projected: torch.Tensor = attn.o_proj(
            output.transpose(1, 2).reshape(*hidden.shape[:2], -1)
        )
        return hidden + projected, keys, values

    if not on_spyre:

        def cpu_block(
            hidden: torch.Tensor,
            rotations: torch.Tensor,
            mask: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            cache_index: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hidden, keys, values = self_attention(
                hidden, rotations, mask, keys, values, cache_index
            )
            return hidden + mlp(layer.post_attention_layernorm(hidden)), keys, values

        return cpu_block

    top_k: int = mlp.gate.top_k
    attention_forward = torch.compile(self_attention, dynamic=False, fullgraph=True)
    prefill_experts = _make_prefill_routed(mlp, top_k)

    def normalize_rows(hidden: torch.Tensor) -> torch.Tensor:
        normalized: torch.Tensor = layer.post_attention_layernorm(hidden)
        return normalized.reshape(-1, hidden.shape[-1])

    norm = torch.compile(normalize_rows, dynamic=False, fullgraph=True)

    def decode_experts(
        rows: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        return _decode_routed_experts(rows, weights, indices, mlp, top_k, BLOCK_SIZE)

    decode_forward = torch.compile(decode_experts, dynamic=False, fullgraph=True)

    def add_experts(hidden: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
        return hidden + routed.to(hidden.dtype).reshape_as(hidden)

    add_forward = torch.compile(add_experts, dynamic=False, fullgraph=True)

    def block(
        hidden: torch.Tensor,
        rotations: torch.Tensor,
        mask: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        cache_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden, keys, values = attention_forward(
            hidden, rotations, mask, keys, values, cache_index
        )
        rows: torch.Tensor = norm(hidden)
        if hidden.shape[1] == 1:
            weights, indices = _route_decode_on_cpu(rows, mlp, top_k, BLOCK_SIZE)
            routed = decode_forward(rows, weights, indices)
        else:
            routed = prefill_experts(rows)
        return add_forward(hidden, routed), keys, values

    return block


def _run_backbone_forward(
    model: Qwen3VLMoeForConditionalGeneration,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
    inputs_embeds: torch.Tensor,
    deepstack: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    del input_ids
    hidden = inputs_embeds
    rope: _qwen_vision.MultimodalRotaryEmbedding = getattr(model, "_spyre_rope")
    blocks: list[Block] = getattr(model, "_spyre_compiled_blocks")
    norm: Callable[[torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_compiled_norm"
    )
    add_vision: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_add_vision"
    )
    rotations = rope(hidden, position_ids)
    for index, block in enumerate(blocks):
        hidden, key_caches[index], value_caches[index] = block(
            hidden,
            rotations,
            attention_mask,
            key_caches[index],
            value_caches[index],
            cache_index,
        )
        if index < len(deepstack):
            hidden = add_vision(hidden, deepstack[index])
    return norm(hidden)


_prefill_forward = partial(
    _qwen_vision.prefill_forward, backbone_forward=_run_backbone_forward
)
_logits_from_embeds = partial(
    _qwen_vision.logits_from_embeds, backbone_forward=_run_backbone_forward
)


def prepare_for_spyre(model: Qwen3VLMoeForConditionalGeneration) -> None:
    decoder = model.model.language_model
    config = decoder.config
    if config.head_dim // 2 < BLOCK_SIZE or config.hidden_act != "silu":
        raise ValueError("Qwen3-VL MoE requires SiLU and stick-aligned RoPE heads")
    if any(
        not isinstance(layer.mlp, Qwen3VLMoeTextSparseMoeBlock)
        for layer in decoder.layers
    ):
        raise ValueError("Qwen3-VL MoE requires routed experts in every decoder layer")

    rotary = decoder.rotary_emb
    rope = _qwen_vision.MultimodalRotaryEmbedding(
        rotary, config.head_dim, rotary.mrope_section
    )
    setattr(model, "_spyre_rope", rope)
    setattr(model, "_spyre_prefill_chunk_size", BLOCK_SIZE)
    setattr(model, "_spyre_default_prefill_chunk_size", BLOCK_SIZE)
    setattr(
        model,
        "_spyre_cpu_submodules",
        [
            "model.visual",
            "model.language_model.rotary_emb",
            "_spyre_rope.original",
            *(
                name
                for name, _ in decoder.named_modules(prefix="model.language_model")
                if name.endswith(".mlp.gate")
            ),
        ],
    )
    hf_common.set_rope_dtype(model, decoder.embed_tokens.weight.dtype)
    hf_common.prebuild_rope_cache(model)
    prepare_lm_head_for_spyre(model)

    on_spyre = hf_common.DEVICE.split(":", 1)[0] == "spyre"
    blocks: list[Block] = []
    for layer in decoder.layers:
        mlp = layer.mlp
        assert isinstance(mlp, Qwen3VLMoeTextSparseMoeBlock)
        if on_spyre:
            prepare_moe_expert_weights(mlp.experts, pad_to_multiple=BLOCK_SIZE)
        blocks.append(_make_block(layer, mlp, on_spyre=on_spyre))
    setattr(model, "_spyre_compiled_blocks", blocks)
    setattr(
        model,
        "_spyre_compiled_norm",
        torch.compile(decoder.norm, dynamic=False) if on_spyre else decoder.norm,
    )
    setattr(
        model,
        "_spyre_add_vision",
        torch.compile(torch.add, dynamic=False) if on_spyre else torch.add,
    )
