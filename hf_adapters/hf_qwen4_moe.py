# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Text generation for stock Transformers 5.26 Qwen4 MoE models on Spyre.

The Qwen3.5 DeltaNet core and MoE kernels are shared. Qwen4's residual streams,
sigmoid output gate, PLE and learned sparse selection retain their own semantics.
PLE and the indexer run on CPU; their stock HF cache belongs to each request,
alongside the device KV/convolution/recurrent tensors in the generation lists.
Requests whose cache fits within the sparse token budget bypass the indexer:
every valid causal token is selected, independently of its learned score.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import build_selection_mask

from hf_adapters import _qwen_commons, hf_common
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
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

SPYRE_TP_CPU_STAGED_MODULES = _qwen_commons.SPYRE_TP_CPU_STAGED_MODULES
# The root tokenizer requires Hub Python and optional grammar dependencies.
# The checkpoint publishes this conventional HF tokenizer for text generation.
TOKENIZER_SUBFOLDER = "tokenizer-compat"
# HF loads CPU branches in the requested weight dtype, while rotary buffers stay
# FP32. Preserve that distinction when restoring CPU-staged modules.
_preserve_cpu_dtypes = True


@dataclass
class Qwen4AuxiliaryCache:
    """Host state retained by shallow prefill cache-list copies.

    ``ndim=0`` keeps this entry intact in the shared cache-prefix selector.
    Nothing is stored on the model, so independent requests cannot share state.
    ``rope_deltas`` is the image prompt's ``[B, 1]`` M-RoPE offset, set by
    multimodal prefill and added to every decode position of the same request.
    """

    cache: DynamicCache
    validity: torch.Tensor
    use_dense_attention: bool = False
    rope_deltas: torch.Tensor | None = None
    ndim: ClassVar[int] = 0


CacheEntry = torch.Tensor | Qwen4AuxiliaryCache
Stages = dict[str, Callable[..., Any]]


def _is_cpu_module(name: str) -> bool:
    return (
        name == "rotary_emb"
        or ".ple." in name
        or ".self_attn.indexer" in name
        or name.endswith((".ple", ".mlp.gate", ".rotary_emb"))
    )


def spyre_tp_replicated_linear_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Only routed experts are sharded; residual streams stay complete."""
    del tp_size
    return {
        name for name, module in model.named_modules() if isinstance(module, nn.Linear)
    }


def spyre_tp_cpu_replicated_modules(model: nn.Module, tp_size: int) -> set[str]:
    """Keep hashing, lexical embeddings and sparse selection on the host."""
    del tp_size
    return {name for name, _ in model.named_modules() if _is_cpu_module(name)}


def _rms_norm(x: torch.Tensor, norm: Any) -> torch.Tensor:
    group_size: int | None = norm.group_size
    if group_size is None:
        output: torch.Tensor = _qwen_commons._rms_norm(x, norm)
        return output
    # Present each normalization group as a row, rather than contracting a
    # residual-stream axis together with the FP32 stick axis in the scheduler.
    grouped: torch.Tensor = x.float().reshape(-1, group_size)
    normalized: torch.Tensor = grouped * torch.rsqrt(
        (grouped * grouped).mean(-1, keepdim=True) + norm.eps
    )
    result: torch.Tensor = (normalized.reshape_as(x) * (1.0 + norm.weight.float())).to(
        x.dtype
    )
    return result


def _mix_streams(
    x: torch.Tensor, mixer: Any, stream_reducer: nn.Linear | None = None
) -> torch.Tensor:
    normalized = _rms_norm(x, mixer.hc_norm)
    return _mix_normalized_streams(normalized, mixer, stream_reducer)


def _mix_normalized_streams(
    normalized: torch.Tensor,
    mixer: Any,
    stream_reducer: nn.Linear | None = None,
) -> torch.Tensor:
    weights: torch.Tensor = F.silu(
        mixer.input_mix_weight_down(normalized) / mixer.hc_count
    )
    weights = torch.sigmoid(mixer.input_mix_weight_up(weights))
    weighted: torch.Tensor = weights * normalized
    output: torch.Tensor = (
        stream_reducer(weighted)
        if stream_reducer is not None
        else weighted.unflatten(-1, (mixer.hc_count, mixer.hidden_size)).mean(-2)
    )
    return output


def _mix_for_block(
    x: torch.Tensor,
    mixer: Any,
    stream_reducer: nn.Linear | None = None,
    injection_expander: nn.Linear | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _mix_normalized_for_block(
        _rms_norm(x, mixer.hc_norm), mixer, stream_reducer, injection_expander
    )


def _mix_normalized_for_block(
    normalized: torch.Tensor,
    mixer: Any,
    stream_reducer: nn.Linear | None = None,
    injection_expander: nn.Linear | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mixed = _mix_normalized_streams(normalized, mixer, stream_reducer)
    injection: torch.Tensor = 2 * torch.sigmoid(
        mixer.block_inject_weight(normalized) / mixer.hc_count
    )
    if injection_expander is not None:
        injection = injection_expander(injection)
    return mixed, injection


def _inject_streams(
    residual: torch.Tensor, output: torch.Tensor, injection: torch.Tensor
) -> torch.Tensor:
    stream_count: int = residual.shape[-1] // output.shape[-1]
    if injection.shape[-1] == stream_count:
        return residual + (output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
    tiled_output: torch.Tensor = output.unflatten(-1, (-1, BLOCK_SIZE)).unsqueeze(-3)
    tiled_injection: torch.Tensor = injection.unflatten(
        -1, (stream_count, 1, BLOCK_SIZE)
    )
    result: torch.Tensor = residual + (tiled_output * tiled_injection).flatten(-3)
    return result


def _prepare_hyper_connections(
    model: Any, backbone: Any, cfg: Any
) -> tuple[nn.Linear, nn.Linear]:
    """Keep stream reduction and injection on a shared, stick-aligned path."""
    hidden_size: int = cfg.hidden_size
    stream_count: int = cfg.hc_count
    dtype: torch.dtype = next(model.parameters()).dtype
    padded_count: int = ((stream_count + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    identity = torch.eye(hidden_size, dtype=dtype, device="cpu") / stream_count
    reducer = nn.Linear(
        stream_count * hidden_size,
        hidden_size,
        bias=False,
        dtype=dtype,
        device="cpu",
    )
    reducer.weight = nn.Parameter(
        torch.cat([identity] * stream_count, dim=1), requires_grad=False
    )
    model._spyre_hc_reduce = reducer
    expansion = torch.zeros(
        stream_count * BLOCK_SIZE, padded_count, dtype=dtype, device="cpu"
    )
    for index in range(stream_count):
        expansion[index * BLOCK_SIZE : (index + 1) * BLOCK_SIZE, index] = 1
    expander = nn.Linear(
        padded_count,
        stream_count * BLOCK_SIZE,
        bias=False,
        dtype=dtype,
        device="cpu",
    )
    expander.weight = nn.Parameter(expansion, requires_grad=False)
    model._spyre_hc_expand = expander
    for layer in backbone.layers:
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            mixer: Any = getattr(layer, name)
            original: nn.Linear = mixer.block_inject_weight
            projection = nn.Linear(
                original.in_features,
                padded_count,
                bias=original.bias is not None,
                dtype=original.weight.dtype,
                device="cpu",
            )
            projection.weight = nn.Parameter(
                F.pad(
                    original.weight.detach().cpu(),
                    (0, 0, 0, padded_count - stream_count),
                ),
                requires_grad=False,
            )
            if original.bias is not None:
                projection.bias = nn.Parameter(
                    F.pad(
                        original.bias.detach().cpu(), (0, padded_count - stream_count)
                    ),
                    requires_grad=False,
                )
            mixer.block_inject_weight = projection
    return reducer, expander


def _prepare_linear_projections(linear: Any, *, native_cpu: bool = False) -> None:
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d"):
        if getattr(linear, name).bias is not None:
            raise ValueError(f"Qwen4 linear_attn.{name} must not have a bias")
    if linear.head_k_dim % BLOCK_SIZE or linear.head_v_dim % BLOCK_SIZE:
        raise ValueError("Qwen4 DeltaNet head dimensions must span whole Spyre sticks")
    constants: _qwen_commons.GDNSpyreConstants = _qwen_commons.prepare_gdn_constants(
        linear, hf_common.DEVICE
    )
    constants.gate_activation = linear.norm.activation
    constants.round_native_activations = True
    linear._spyre_gdn = constants
    linear._spyre_native_cpu = native_cpu
    if native_cpu:
        return
    qkvz = torch.cat(
        (
            linear.in_proj_qkv.weight.detach().cpu(),
            linear.in_proj_z.weight.detach().cpu(),
        )
    )
    ba = _qwen_commons.pad_ba_weight(
        linear.in_proj_b.weight.detach().cpu(), linear.in_proj_a.weight.detach().cpu()
    )
    for name, weight in (("_spyre_in_proj_qkvz", qkvz), ("_spyre_in_proj_ba", ba)):
        projection = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype
        )
        projection.weight = nn.Parameter(weight, requires_grad=False)
        setattr(linear, name, projection)
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d"):
        setattr(linear, name, nn.Identity())


def _make_compiled_block(
    layer: Any,
    stream_reducer: nn.Linear,
    injection_expander: nn.Linear,
    query_projection: nn.Module | None,
    gate_projection: nn.Module | None,
    head_dim: int,
    top_k: int,
    stick_size: int,
    tp_group_name: str | None,
) -> Stages:
    mlp: Any = layer.mlp

    def norm_attention(x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, layer.attn_hyper_connection.hc_norm)

    def mix_attention(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _mix_normalized_for_block(
            x,
            layer.attn_hyper_connection,
            stream_reducer,
            injection_expander,
        )

    def norm_mlp(x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, layer.mlp_hyper_connection.hc_norm)

    def mix_mlp(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mixed, injection = _mix_normalized_for_block(
            x,
            layer.mlp_hyper_connection,
            stream_reducer,
            injection_expander,
        )
        return mixed.flatten(0, 1), injection

    def prefill_experts(x: torch.Tensor, routing: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = _qwen_commons._prefill_routed_experts(x, routing, mlp)
        return output

    def decode_experts(
        x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        # Spyre gathers carry exact FP32 indices; eager CPU indexing requires integers.
        if x.device.type == "cpu":
            indices = indices.to(torch.long)
        output: torch.Tensor = _qwen_commons._decode_routed_experts(
            x, weights, indices, mlp, top_k, stick_size
        )
        return output

    def finish_mlp(
        x: torch.Tensor,
        routed: torch.Tensor,
    ) -> torch.Tensor:
        reduced: torch.Tensor = _qwen_commons._reduce_expert_output_fp32(
            routed, tp_group_name
        )
        output: torch.Tensor = reduced + _qwen_commons._shared_expert(x, mlp)
        return output

    stages: Stages = {
        "norm_attention": torch.compile(norm_attention, dynamic=False),
        "mix_attention": torch.compile(mix_attention, dynamic=False),
        "norm_mlp": torch.compile(norm_mlp, dynamic=False),
        "mix_mlp": torch.compile(mix_mlp, dynamic=False),
        "prefill_experts": torch.compile(
            prefill_experts, dynamic=False, fullgraph=True
        ),
        "decode_experts": torch.compile(decode_experts, dynamic=False, fullgraph=True),
        "finish_mlp": torch.compile(finish_mlp, dynamic=False, fullgraph=True),
        # Keep the expert/shared output in its 2D layout before expanding it
        # into the residual streams; fusing these ranks breaks Spyre planning.
        "inject_mlp": torch.compile(_inject_streams, dynamic=False, fullgraph=True),
    }
    if layer.layer_type == "linear_attention":
        linear: Any = layer.linear_attn

        def project_linear(
            x: torch.Tensor, valid: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            masked = x * valid[:, :, None]
            dtype: torch.dtype = (
                x.dtype if x.device.type == "cpu" else _qwen_commons.core_dtype(x.dtype)
            )
            return linear._spyre_in_proj_qkvz(masked).to(
                dtype
            ), linear._spyre_in_proj_ba(masked).to(dtype)

        def finish_linear(
            residual: torch.Tensor, output: torch.Tensor, injection: torch.Tensor
        ) -> torch.Tensor:
            projected: torch.Tensor = (
                output
                if linear._spyre_native_cpu and output.device.type == "cpu"
                else linear.out_proj(output.to(residual.dtype))
            )
            return _inject_streams(residual, projected, injection)

        stages.update(
            project=torch.compile(project_linear, dynamic=False),
            token=torch.compile(
                _qwen_commons.gdn_token_graph, dynamic=False, fullgraph=True
            ),
            finish_attention=torch.compile(finish_linear, dynamic=False),
        )
    else:
        attn: Any = layer.self_attn
        assert query_projection is not None and gate_projection is not None

        def project_attention(
            x: torch.Tensor, freqs: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            batch, length = x.shape[:2]
            query = query_projection(x).view(batch, length, -1, head_dim)
            key = attn.k_proj(x).view(batch, length, -1, head_dim)
            value = attn.v_proj(x).view(batch, length, -1, head_dim).transpose(1, 2)
            query = apply_rope_matmul(
                _rms_norm(query, attn.q_norm).transpose(1, 2), freqs
            )
            key = apply_rope_matmul(_rms_norm(key, attn.k_norm).transpose(1, 2), freqs)
            return query, key, value, gate_projection(x)

        def attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: torch.Tensor,
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=attn.scaling,
                enable_gqa=True,
            )

        def finish_attention(
            residual: torch.Tensor,
            output: torch.Tensor,
            gate: torch.Tensor,
            injection: torch.Tensor,
        ) -> torch.Tensor:
            output = output.transpose(1, 2).reshape(*residual.shape[:2], -1)
            return _inject_streams(
                residual, attn.o_proj(output * torch.sigmoid(gate)), injection
            )

        stages.update(
            project=torch.compile(project_attention, dynamic=False),
            cache=torch.compile(kv_cache_update, dynamic=False),
            attention=torch.compile(attention, dynamic=False),
            finish_attention=torch.compile(finish_attention, dynamic=False),
        )
    return stages


def _allocate_caches(
    model: Any,
    batch_size: int,
    max_cache_len: int,
    dtype: torch.dtype,
    device: str | torch.device,
) -> tuple[list[CacheEntry], list[CacheEntry]]:
    cfg: Any = text_config(model.config)
    backbone: Any = get_backbone(model)
    keys: list[CacheEntry] = []
    values: list[CacheEntry] = []
    for layer in backbone.layers:
        if layer.layer_type == "indexed_attention":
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
        else:
            constants: _qwen_commons.GDNSpyreConstants = layer.linear_attn._spyre_gdn
            keys.append(
                torch.zeros(
                    batch_size,
                    constants.kernel_size - 1,
                    constants.conv_dim,
                    dtype=(
                        dtype
                        if torch.device(device).type == "cpu"
                        else _qwen_commons.core_dtype(dtype)
                    ),
                    device=device,
                )
            )
            values.append(
                torch.zeros(
                    2 * batch_size * constants.num_v_heads,
                    constants.head_v_dim,
                    constants.head_k_dim,
                    dtype=torch.float16,
                    device=device,
                )
            )
    auxiliary = Qwen4AuxiliaryCache(
        DynamicCache(config=cfg),
        torch.zeros(batch_size, max_cache_len, dtype=torch.bool),
        # Decide for the whole request: skipping compressed-state updates is
        # safe only when its allocated capacity cannot outgrow any token budget.
        use_dense_attention=all(
            max_cache_len <= layer.self_attn.indexer.token_budget
            for layer in backbone.layers
            if layer.layer_type == "indexed_attention"
        ),
    )
    keys.append(auxiliary)
    values.append(auxiliary)
    return keys, values


def _run_linear_attention(
    stages: Stages,
    linear: Any,
    mixed: torch.Tensor,
    valid: torch.Tensor,
    conv: torch.Tensor,
    recurrent: torch.Tensor,
    *,
    native_cache: DynamicCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    constants: _qwen_commons.GDNSpyreConstants = linear._spyre_gdn
    if linear._spyre_native_cpu and mixed.device.type == "cpu":
        if native_cache is None:
            raise ValueError("Qwen4 native CPU DeltaNet requires the request cache")
        # The stock CPU convolution and chunked DeltaNet preserve BF16 rounding
        # at router-sensitive boundaries. The device's compensated FP32 graph
        # and split FP16 recurrent state are validated separately on Spyre.
        native_output: torch.Tensor = linear(
            mixed, cache=native_cache, attention_mask=valid
        )
        native_conv: torch.Tensor | None = native_cache.get_conv_state(linear.layer_idx)
        native_recurrent: torch.Tensor | None = native_cache.get_recurrent_state(
            linear.layer_idx
        )
        assert native_conv is not None and native_recurrent is not None
        hi, lo = _qwen_commons.split_hilo(native_recurrent.transpose(-1, -2))
        packed: torch.Tensor = torch.cat((hi, lo), dim=0).reshape_as(recurrent)
        history: torch.Tensor = native_conv[
            ..., -(constants.kernel_size - 1) :
        ].transpose(1, 2)
        return native_output, history, packed
    qkvz, ba = stages["project"](mixed, valid)
    output = torch.zeros(
        *mixed.shape[:2], constants.value_dim, dtype=qkvz.dtype, device=mixed.device
    )
    selector_key = (mixed.shape[1], qkvz.dtype, str(qkvz.device))
    selectors: tuple[torch.Tensor, ...] | None = linear._spyre_selectors.get(
        selector_key
    )
    if selectors is None:
        selectors = _qwen_commons.token_selectors(
            mixed.shape[1], qkvz.dtype, qkvz.device
        )
        linear._spyre_selectors[selector_key] = selectors
    for selector in selectors:
        output, conv, recurrent = stages["token"](
            qkvz,
            ba,
            selector,
            output,
            conv,
            recurrent,
            *constants.tensors,
            **constants.static(),
        )
    return output, conv, recurrent


def _run_mlp(
    stages: Stages, mlp: Any, hidden: torch.Tensor, top_k: int, stick_size: int
) -> torch.Tensor:
    x: torch.Tensor
    injection: torch.Tensor
    x, injection = stages["mix_mlp"](stages["norm_mlp"](hidden))
    if hidden.shape[1] == 1:
        weights, indices = _qwen_commons._route_decode_on_cpu(x, mlp, top_k, stick_size)
        routed = stages["decode_experts"](x, weights, indices)
    else:
        routing: torch.Tensor = _qwen_commons._moe_prefill_routing(x, mlp, top_k)
        experts: Any = mlp.experts
        with named_moe_prefill_inputs(
            x, experts.gate_proj, experts.up_proj, experts.down_proj
        ):
            with optional_spyre_config_patch({"allow_all_ops_in_lx_planning": True}):
                routed = stages["prefill_experts"](x, routing)
    output: torch.Tensor = stages["finish_mlp"](x, routed)
    result: torch.Tensor = stages["inject_mlp"](
        hidden, output.reshape(*hidden.shape[:2], -1), injection
    )
    return result


def _dense_attention_selection(
    auxiliary: Qwen4AuxiliaryCache,
    query_indices: torch.Tensor,
    query_validity: torch.Tensor,
    kv_length: int,
) -> torch.Tensor:
    """Select all causal, non-padding keys when the whole cache fits the budget."""
    key_indices: torch.Tensor = torch.arange(kv_length, device="cpu")
    causal: torch.Tensor = key_indices[None, :] <= query_indices[:, None]
    selection: torch.Tensor = (
        causal[None]
        & auxiliary.validity[:, None, :kv_length]
        & query_validity[:, :, None]
    )
    return selection.unsqueeze(1)


def _run_backbone_forward(
    model: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[CacheEntry],
    value_caches: list[CacheEntry],
    cache_index: torch.Tensor,
    *,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the decoder stack and final mixer over one prefill chunk or decode step.

    ``inputs_embeds`` replaces the token embeddings (e.g. with merged image
    features); ``input_ids`` must still hold the original ids, which PLE hashes.
    ``position_ids`` is ``[B, S]`` or a ``[3, B, S]`` M-RoPE grid.
    """
    backbone: Any = get_backbone(model)
    auxiliary = key_caches[-1]
    assert isinstance(auxiliary, Qwen4AuxiliaryCache)
    valid: torch.Tensor = query_validity_mask(attn_mask)
    indices: torch.Tensor = cache_index.to("cpu", torch.long)
    cpu_valid: torch.Tensor = valid.to("cpu", torch.bool)
    auxiliary.validity.index_copy_(1, indices, cpu_valid)
    compression_mask: torch.Tensor | None = None
    if not auxiliary.use_dense_attention:
        extent = int(indices[-1].item()) + 1
        compression_mask = F.pad(
            auxiliary.validity[:, :extent].long().cumsum(1), (1, 0)
        )
    ids = input_ids.to("cpu", torch.long)
    cfg: Any = text_config(model.config)
    ple_ids = ids
    if cfg.ple_layer_ids:
        eos_spec: int | list[int] | None = cfg.eos_token_id
        if eos_spec is None:
            raise ValueError("Qwen4 PLE requires an EOS token id")
        eos: int = eos_spec[0] if isinstance(eos_spec, list) else eos_spec
        ple_ids = ids.masked_fill(~cpu_valid, eos)
    embeddings: torch.Tensor = (
        embed_text_tokens(model, input_ids) if inputs_embeds is None else inputs_embeds
    )
    freqs: torch.Tensor = model._spyre_rope(embeddings, position_ids)
    native_rope: tuple[torch.Tensor, torch.Tensor] | None = None
    if not auxiliary.use_dense_attention:
        native_rope = backbone.rotary_emb(embeddings.to("cpu"), position_ids.to("cpu"))
    dense_selections: dict[int, torch.Tensor] = {}
    hidden: torch.Tensor = model._spyre_expand_streams(embeddings)
    for index, layer in enumerate(backbone.layers):
        stages: Stages = model._spyre_compiled_blocks[index]
        if layer.ple is not None:
            lexical: torch.Tensor = layer.ple(
                hidden.to("cpu"), ple_ids, auxiliary.cache, conv_mask=cpu_valid
            )
            hidden = model._spyre_add_ple(
                hidden, lexical.to(hidden.device, hidden.dtype)
            )
        mixed, injection = stages["mix_attention"](stages["norm_attention"](hidden))
        key = key_caches[index]
        value = value_caches[index]
        assert isinstance(key, torch.Tensor) and isinstance(value, torch.Tensor)
        if layer.layer_type == "linear_attention":
            output, new_conv, new_recurrent = _run_linear_attention(
                stages,
                layer.linear_attn,
                mixed,
                valid,
                key,
                value,
                native_cache=auxiliary.cache,
            )
            hidden = stages["finish_attention"](hidden, output, injection)
            key.copy_(new_conv)
            value.copy_(new_recurrent)
        else:
            query, projected_key, projected_value, gate = stages["project"](
                mixed, freqs
            )
            key, value = stages["cache"](
                projected_key, projected_value, key, value, cache_index
            )
            selection: torch.Tensor | None
            if auxiliary.use_dense_attention:
                selection = dense_selections.get(key.shape[2])
                if selection is None:
                    selection = _dense_attention_selection(
                        auxiliary, indices, cpu_valid, key.shape[2]
                    ).to(query.device)
                    dense_selections[key.shape[2]] = selection
            else:
                assert native_rope is not None and compression_mask is not None
                topk: torch.Tensor = layer.self_attn.indexer(
                    mixed.to("cpu"),
                    native_rope,
                    compression_mask,
                    cache=auxiliary.cache,
                )
                selection = build_selection_mask(topk, key.shape[2]).unsqueeze(1)
                selection = selection.to(query.device)
            output = stages["attention"](query, key, value, selection)
            hidden = stages["finish_attention"](hidden, output, gate, injection)
        hidden = _run_mlp(
            stages, layer.mlp, hidden, cfg.num_experts_per_tok, model._spyre_stick_size
        )
    normalized: torch.Tensor = model._spyre_compiled_norm(
        model._spyre_final_hc_norm(hidden)
    )
    return normalized


def _run_forward(
    model: Any,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[CacheEntry],
    value_caches: list[CacheEntry],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    hidden = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    output: torch.Tensor = run_lm_head(model, hidden)
    return output


def prepare_for_spyre(model: Any, *, use_native_cpu: bool = True) -> None:
    cfg: Any = text_config(model.config)
    backbone: Any = get_backbone(model)
    if set(cfg.layer_types) - {"linear_attention", "indexed_attention"} or len(
        cfg.layer_types
    ) != len(backbone.layers):
        raise ValueError(
            "Qwen4 requires one linear_attention/indexed_attention type per layer"
        )
    if cfg.hidden_act != "silu" or not cfg.norm_topk_prob:
        raise ValueError(
            "Qwen4 currently requires SiLU experts and normalized top-k routing"
        )
    if (cfg.output_gate_type or cfg.hidden_act) not in {"sigmoid", "silu"}:
        raise ValueError("Qwen4 DeltaNet output gate must be sigmoid or SiLU")
    if cfg.head_dim // 2 < BLOCK_SIZE:
        raise ValueError("Qwen4 attention head_dim must be at least 128 for Spyre RoPE")
    model._spyre_rope = PrecomputedRotaryEmbedding(
        backbone.rotary_emb, padded_head_dim=cfg.head_dim
    )
    model._spyre_head_dim = cfg.head_dim
    model._spyre_prefill_chunk_size = BLOCK_SIZE
    model._spyre_cache_allocator = _allocate_caches
    model._spyre_q_projs = nn.ModuleList()
    model._spyre_gate_projs = nn.ModuleList()
    model._spyre_cpu_submodules = [
        name
        for name, _ in model.named_modules()
        if name.endswith((".ple", ".self_attn.indexer", ".mlp.gate", ".rotary_emb"))
    ]
    # PrecomputedRotaryEmbedding registers the same rotary module as ``original``.
    # Hold back both aliases so the device move cannot round the indexer's RoPE.
    model._spyre_cpu_submodules.append("_spyre_rope.original")
    # Common loading temporarily detaches CPU modules before prebuilding RoPE.
    # Build it while ``original`` still exposes the native FP32 frequencies.
    hf_common.set_rope_dtype(model, next(model.parameters()).dtype)
    hf_common.prebuild_rope_cache(model)
    stream_reducer, injection_expander = _prepare_hyper_connections(
        model, backbone, cfg
    )
    prepare_lm_head_for_spyre(model)

    def expand_streams(hidden: torch.Tensor) -> torch.Tensor:
        return hidden.repeat(1, 1, cfg.hc_count)

    def final_hc_norm(hidden: torch.Tensor) -> torch.Tensor:
        return _rms_norm(hidden, backbone.hyper_connection_mixer.hc_norm)

    def final_mixer(normalized: torch.Tensor) -> torch.Tensor:
        return _mix_normalized_streams(
            normalized, backbone.hyper_connection_mixer, stream_reducer
        )

    model._spyre_expand_streams = torch.compile(expand_streams, dynamic=False)
    model._spyre_add_ple = torch.compile(torch.add, dynamic=False)
    model._spyre_final_hc_norm = torch.compile(final_hc_norm, dynamic=False)
    model._spyre_compiled_norm = torch.compile(final_mixer, dynamic=False)
    try:
        from torch_spyre._C import get_elem_in_stick

        stick_size: int = get_elem_in_stick(next(model.parameters()).dtype)
    except ImportError:
        stick_size = BLOCK_SIZE
    model._spyre_stick_size = stick_size
    rope_dim = int(cfg.head_dim * cfg.rope_parameters.get("partial_rotary_factor", 1.0))
    permutation: torch.Tensor | None = (
        rope_dim_permutation(cfg.head_dim, rope_dim)
        if rope_dim != cfg.head_dim
        else None
    )
    blocks: list[Stages] = []
    for layer in backbone.layers:
        mesh: Any = getattr(layer.mlp.experts, "_hf_device_mesh", None)
        group_name: str | None = (
            mesh.get_group().group_name if mesh is not None else None
        )
        prepare_moe_expert_weights(layer.mlp.experts)
        query_projection: nn.Module | None = None
        gate_projection: nn.Module | None = None
        if layer.layer_type == "indexed_attention":
            query_projection, gate_projection = (
                _qwen_commons._prepare_attention_projections(
                    model, layer, cfg.head_dim, permutation
                )
            )
        else:
            _prepare_linear_projections(
                layer.linear_attn,
                native_cpu=use_native_cpu and hf_common.DEVICE.split(":")[0] == "cpu",
            )
            layer.linear_attn._spyre_selectors = {}
        blocks.append(
            _make_compiled_block(
                layer,
                stream_reducer,
                injection_expander,
                query_projection,
                gate_projection,
                cfg.head_dim,
                cfg.num_experts_per_tok,
                stick_size,
                group_name,
            )
        )
    model._spyre_compiled_blocks = blocks
