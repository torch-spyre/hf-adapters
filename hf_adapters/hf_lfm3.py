"""Spyre adapter for LFM3's full attention, sliding attention and short convs."""

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.lfm3.modeling_lfm3 import (
    Lfm3Attention,
    Lfm3DecoderLayer,
    Lfm3ForCausalLM,
    Lfm3ShortConv,
)

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    InvFreqShim,
    PrecomputedRotaryEmbedding,
    add_causal_sliding_window_band,
    allocate_kv_cache_tensor,
    apply_rope_matmul,
    embed_text_tokens,
    kv_cache_update,
    permute_proj_for_rope,
    prepare_lm_head_for_spyre,
    query_validity_mask,
    reject_dynamic_rope,
    rope_dim_permutation,
    run_lm_head,
)
from hf_adapters.hf_lfm2 import _padding_mask

Tensor = torch.Tensor
AttentionBlock = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]
]
ConvBlock = tuple[
    Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    Callable[[Tensor, Tensor, bool], tuple[Tensor, Tensor]],
    Callable[[Tensor, Tensor, Tensor], Tensor],
]


def _finish_layer(layer: Lfm3DecoderLayer, residual: Tensor, output: Tensor) -> Tensor:
    hidden = residual + layer.post_operator_norm(output)
    feed_forward = layer.feed_forward
    normed = layer.ffn_norm(hidden)
    output = feed_forward.w2(F.silu(feed_forward.w1(normed)) * feed_forward.w3(normed))
    result: Tensor = hidden + layer.post_ffn_norm(output)
    return result


def _make_attention_block(layer: Lfm3DecoderLayer) -> AttentionBlock:
    attn: Lfm3Attention = getattr(layer, "self_attn")

    def forward(
        hidden: Tensor,
        freqs: Tensor,
        mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        cache_index: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        normed = layer.operator_norm(hidden)
        batch, length, _ = normed.shape
        shape = (batch, length, -1, attn.head_dim)
        query = attn.q_norm(attn.q_proj(normed).view(shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(normed).view(shape)).transpose(1, 2)
        value = attn.v_proj(normed).view(shape).transpose(1, 2)
        query = apply_rope_matmul(query, freqs)
        key = apply_rope_matmul(key, freqs)
        key_cache, value_cache = kv_cache_update(
            key, value, key_cache, value_cache, cache_index
        )
        output = (
            F.scaled_dot_product_attention(
                query,
                key_cache,
                value_cache,
                attn_mask=mask,
                scale=attn.scaling,
                enable_gqa=True,
            )
            .transpose(1, 2)
            .reshape(batch, length, -1)
        )
        if attn.g_proj is not None:
            output = output * attn.g_proj(normed).sigmoid()
        output = attn.o_proj(output)
        return _finish_layer(layer, hidden, output), key_cache, value_cache

    return torch.compile(forward, dynamic=False)


def _make_conv_block(layer: Lfm3DecoderLayer) -> ConvBlock:
    conv: Lfm3ShortConv = getattr(layer, "conv")
    weight = conv.conv.weight.detach().to("cpu")
    taps = weight.shape[-1]
    identity = torch.eye(BLOCK_SIZE, dtype=weight.dtype)
    tap_weights = nn.ParameterList(
        nn.Parameter(
            weight[None, :, 0, index, None].expand(1, -1, BLOCK_SIZE).contiguous(),
            requires_grad=False,
        )
        for index in range(taps)
    )
    shifts = nn.ParameterList()
    wrap_masks = nn.ParameterList()
    decode_select = nn.ParameterList()
    for lag in range(1, taps):
        wrap_mask = torch.zeros(1, 1, BLOCK_SIZE, dtype=weight.dtype)
        wrap_mask[..., :lag] = 1
        select = torch.zeros_like(identity)
        select[-lag, 0] = 1
        shifts.append(
            nn.Parameter(torch.roll(identity, lag, dims=1), requires_grad=False)
        )
        wrap_masks.append(nn.Parameter(wrap_mask, requires_grad=False))
        decode_select.append(nn.Parameter(select, requires_grad=False))
    shift_state = torch.roll(identity, -1, dims=1)
    shift_state[0, -1] = 0
    append_token = torch.zeros_like(identity)
    append_token[0, -1] = 1
    decode_update = nn.ParameterList(
        nn.Parameter(matrix, requires_grad=False)
        for matrix in (shift_state, append_token)
    )
    conv.add_module("_spyre_taps", tap_weights)
    conv.add_module("_spyre_shifts", shifts)
    conv.add_module("_spyre_wrap_masks", wrap_masks)
    conv.add_module("_spyre_decode_select", decode_select)
    conv.add_module("_spyre_decode_update", decode_update)

    def project(hidden: Tensor, validity: Tensor) -> tuple[Tensor, Tensor]:
        normed = layer.operator_norm(hidden) * validity.unsqueeze(-1)
        left, right, value = conv.in_proj(normed).transpose(1, 2).chunk(3, dim=1)
        return (left * value).contiguous(), right.contiguous()

    def convolve(
        current: Tensor, previous: Tensor, decode: bool
    ) -> tuple[Tensor, Tensor]:
        """Convolve one stick, or the first column of a padded decode stick."""
        output = tap_weights[-1] * current
        for index in range(taps - 1):
            if decode:
                lagged = previous @ decode_select[index]
            else:
                shift: Tensor = shifts[index]
                wrap: Tensor = wrap_masks[index]
                lagged = (previous @ shift) * wrap + (current @ shift) * (1 - wrap)
            output = output + tap_weights[-2 - index] * lagged
        if conv.conv.bias is not None:
            output = output + conv.conv.bias[None, :, None]
        state = (
            previous @ decode_update[0] + current @ decode_update[1]
            if decode
            else current
        )
        return output, state

    def finish(hidden: Tensor, gate: Tensor, output: Tensor) -> Tensor:
        projected = conv.out_proj((gate * output).transpose(1, 2).contiguous())
        return _finish_layer(layer, hidden, projected)

    return (
        torch.compile(project, dynamic=False),
        torch.compile(convolve, dynamic=False),
        torch.compile(finish, dynamic=False),
    )


def _allocate_caches(
    model: Lfm3ForCausalLM,
    batch_size: int,
    max_cache_len: int,
    dtype: torch.dtype,
    device: str | torch.device,
) -> tuple[list[Tensor], list[Tensor]]:
    keys: list[Tensor] = []
    values: list[Tensor] = []
    config = model.config
    assert config.layer_types is not None
    for layer_type in config.layer_types:
        if layer_type == "conv":
            keys.append(
                torch.zeros(
                    batch_size,
                    config.hidden_size,
                    BLOCK_SIZE,
                    dtype=dtype,
                    device=device,
                )
            )
            values.append(torch.zeros(1, dtype=dtype, device=device))
        else:
            shape = (
                batch_size,
                config.num_key_value_heads,
                max_cache_len,
                config.head_dim,
                dtype,
                device,
            )
            keys.append(allocate_kv_cache_tensor(*shape))
            values.append(allocate_kv_cache_tensor(*shape))
    return keys, values


def _run_backbone_forward(
    model: Lfm3ForCausalLM,
    input_ids: Tensor,
    position_ids: Tensor,
    attn_mask: Tensor,
    key_caches: list[Tensor],
    value_caches: list[Tensor],
    cache_index: Tensor,
) -> Tensor:
    hidden: Tensor = embed_text_tokens(model, input_ids)
    batch, length, _ = hidden.shape
    ropes: nn.ModuleDict = getattr(model, "_spyre_rope")
    freqs: dict[str, Tensor] = {
        kind: rope(hidden, position_ids) for kind, rope in ropes.items()
    }
    masks = {"full_attention": attn_mask}
    if "sliding_attention" in freqs:
        coords = cache_index[None, :].expand(batch, -1)
        masks["sliding_attention"] = add_causal_sliding_window_band(
            attn_mask, coords, model.config.sliding_window
        )
    decode = length == 1
    validity: Tensor = (
        _padding_mask(attn_mask, length, cache_index)
        if decode
        else query_validity_mask(attn_mask)
    )
    blocks: list[AttentionBlock | ConvBlock] = getattr(model, "_spyre_compiled_blocks")
    assert model.config.layer_types is not None
    for index, (kind, block) in enumerate(zip(model.config.layer_types, blocks)):
        if not isinstance(block, tuple):
            hidden, key_caches[index], value_caches[index] = block(
                hidden,
                freqs[kind],
                masks[kind],
                key_caches[index],
                value_caches[index],
                cache_index,
            )
            continue
        project, convolve, finish = block
        padded = F.pad(hidden, (0, 0, 0, BLOCK_SIZE - 1)) if decode else hidden
        current, gate = project(padded, validity)
        state = key_caches[index]
        outputs: list[Tensor] = []
        for chunk in current.split(BLOCK_SIZE, dim=-1):
            output, state = convolve(chunk.contiguous(), state, decode)
            outputs.append(output)
        key_caches[index].copy_(state)
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        hidden = finish(padded, gate, output)
        if decode:
            hidden = hidden[:, :1]
    norm: Callable[[Tensor], Tensor] = getattr(model, "_spyre_compiled_norm")
    return norm(hidden)


def _run_forward(
    model: Lfm3ForCausalLM,
    input_ids: Tensor,
    position_ids: Tensor,
    attn_mask: Tensor,
    key_caches: list[Tensor],
    value_caches: list[Tensor],
    cache_index: Tensor,
) -> Tensor:
    hidden = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    logits: Tensor = run_lm_head(model, hidden)
    return logits


def _expand_attention_gate(attn: Lfm3Attention) -> None:
    """Project one gate per channel to avoid restickifying a narrow head axis."""
    gate = attn.g_proj
    if gate is None:
        return
    weight = gate.weight.detach().cpu().repeat_interleave(attn.head_dim, dim=0)
    gate.weight = nn.Parameter(weight, requires_grad=False)
    gate.out_features = weight.shape[0]


def prepare_for_spyre(model: Lfm3ForCausalLM) -> None:
    """Prepare an LFM3 causal LM with stick-aligned attention heads."""
    config = model.config
    if config.head_dim % (2 * BLOCK_SIZE) or not 1 <= config.conv_L_cache <= BLOCK_SIZE:
        raise ValueError(
            "LFM3 requires stick-aligned heads and a convolution kernel no wider than one stick"
        )
    assert config.layer_types is not None
    backbone = model.model
    rotary = backbone.rotary_emb
    reject_dynamic_rope(rotary, "LFM3")
    ropes = nn.ModuleDict()
    permutations: dict[str, Tensor] = {}
    for kind in rotary.layer_types:
        inv_freq: Tensor = getattr(rotary, f"{kind}_inv_freq")
        scaling: float = getattr(rotary, f"{kind}_attention_scaling")
        ropes[kind] = PrecomputedRotaryEmbedding(
            InvFreqShim(inv_freq, scaling), padded_head_dim=config.head_dim
        )
        if inv_freq.numel() * 2 != config.head_dim:
            permutations[kind] = rope_dim_permutation(
                config.head_dim, inv_freq.numel() * 2
            )
    for kind, layer in zip(config.layer_types, backbone.layers):
        if kind == "conv":
            continue
        attn: Lfm3Attention = getattr(layer, "self_attn")
        _expand_attention_gate(attn)
        if kind in permutations:
            perm = permutations[kind]
            for proj, norm in ((attn.q_proj, attn.q_norm), (attn.k_proj, attn.k_norm)):
                permute_proj_for_rope(
                    proj, proj.out_features // config.head_dim, config.head_dim, perm
                )
                norm.weight = nn.Parameter(
                    norm.weight.detach().cpu()[perm].to(norm.weight.device),
                    requires_grad=False,
                )
    blocks: list[AttentionBlock | ConvBlock] = [
        _make_conv_block(layer) if kind == "conv" else _make_attention_block(layer)
        for kind, layer in zip(config.layer_types, backbone.layers)
    ]
    setattr(model, "_spyre_rope", ropes)
    setattr(model, "_spyre_cache_allocator", _allocate_caches)
    setattr(model, "_spyre_compiled_blocks", blocks)
    setattr(
        model,
        "_spyre_compiled_norm",
        torch.compile(backbone.embedding_norm, dynamic=False),
    )
    prepare_lm_head_for_spyre(model)
