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
HuggingFace Transformers adapter for Phi-3/Phi-4 models on Spyre.

Phi-3 differences from Granite:
- Combined QKV projection (split at prepare time)
- Combined gate+up MLP (split at prepare time)
- Partial RoPE: only ``partial_rotary_factor`` of head_dim is rotated.
  Handled by identity-padding rotary frequencies so that full-head
  rotary application passes through non-rotated dims.
- No embedding/residual/logits multipliers

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained("microsoft/Phi-4-mini-instruct")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

import warnings
from dataclasses import dataclass
from typing import Any

import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DenseAttention,
    PrecomputedRotaryEmbedding,
    _pad_proj_input_simple,
    _pad_proj_output_simple,
    apply_rope_matmul,
    compile_block,
    embed_text_tokens,
    get_backbone,
    make_cpu_rotary_embedding,
    pad_qk_proj_for_rope,
    permute_proj_for_rope,
    prepare_lm_head_for_spyre,
    rope_dim_permutation,
    run_lm_head,
)
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_CPU_REPLICATED,
    SPYRE_CPU_ROWWISE,
    SPYRE_ROWWISE,
    SPYRE_ROWWISE_SPLIT_INPUT,
    spyre_compiled_all_reduce,
)

# ---------------------------------------------------------------------------
# Weight splitting
#
# Partial-RoPE alignment (rope_dim_permutation / permute_proj_for_rope /
# pad_qk_proj_for_rope) is shared with hf_gpt_neox and lives in hf_common.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tensor parallelism
#
# Transformers' Phi-3 plan cuts the fused qkv_proj / gate_up_proj weights into
# equal row blocks and all-gathers their outputs, so a block can straddle the
# Q/K/V or gate/up boundary. This adapter splits those weights itself and never
# calls the fused modules, so it would see a shard with no gather. Instead the
# fused weights load whole on CPU and each rank keeps only its own heads and
# neurons, which leaves o_proj and down_proj with rank-local inputs.
#
# A layout whose heads or MLP width do not divide by the TP size cannot give
# every rank whole heads. o_proj and down_proj then load replicated, so
# _tp_placement picks the full-model path and every rank runs the whole model.
# ---------------------------------------------------------------------------

_FUSED_MODULE_SUFFIXES = (".self_attn.qkv_proj", ".mlp.gate_up_proj")

# Styles that split o_proj/down_proj by input column. Replicated styles also
# leave a mesh on the module, so the mesh alone does not mean "sharded".
_ROW_SHARDED_STYLES = frozenset(
    {SPYRE_ROWWISE, SPYRE_ROWWISE_SPLIT_INPUT, SPYRE_CPU_ROWWISE}
)


@dataclass(frozen=True)
class _TpPlacement:
    """This process's position in the tensor-parallel group."""

    rank: int = 0
    size: int = 1
    group_name: str | None = None


def _is_row_sharded(proj: nn.Module) -> bool:
    """True when the TP loader split ``proj`` by input column across ranks."""
    mesh = getattr(proj, "_hf_device_mesh", None)
    return (
        mesh is not None
        and mesh.size() > 1
        and getattr(proj, "_hf_tp_plan", None) in _ROW_SHARDED_STYLES
    )


def _is_cpu_replicated(proj: nn.Module | None) -> bool:
    """True when the TP loader kept ``proj`` whole on CPU.

    Accepts ``None``: the fused projections are nulled after the split, so a
    repeated ``prepare_for_spyre`` call passes ``None`` here (``getattr``
    then yields ``None`` and the check is simply False).
    """
    return getattr(proj, "_hf_tp_plan", None) == SPYRE_CPU_REPLICATED


def _output_projections(model) -> dict[str, nn.Module]:
    """Every layer's o_proj and down_proj, keyed by module path."""
    prefix = "model.layers" if hasattr(model, "model") else "layers"
    projections = {}
    for i, layer in enumerate(get_backbone(model).layers):
        projections[f"{prefix}.{i}.self_attn.o_proj"] = layer.self_attn.o_proj
        projections[f"{prefix}.{i}.mlp.down_proj"] = layer.mlp.down_proj
    return projections


def _tp_placement(model) -> _TpPlacement:
    """Read the TP position from how the loader placed o_proj and down_proj.

    Per-rank slicing is only correct when every o_proj and down_proj is
    row-sharded, so each one reduces this rank's partial sum. When they are
    all replicated (for example ``tp_plan={}``) every rank runs the full model.
    A mix would leave some projections with the wrong input width, so it is
    rejected.
    """
    projections = _output_projections(model)
    sharded = {name: _is_row_sharded(proj) for name, proj in projections.items()}
    if not any(sharded.values()):
        return _TpPlacement()
    if not all(sharded.values()):
        replicated = sorted(
            name for name, is_sharded in sharded.items() if not is_sharded
        )
        raise ValueError(
            "Phi-3 TP: o_proj and down_proj must all be row-sharded or all "
            f"replicated, but these are replicated while others are sharded: "
            f"{', '.join(replicated)}"
        )
    mesh = get_backbone(model).layers[0].self_attn.o_proj._hf_device_mesh
    return _TpPlacement(
        rank=mesh.get_local_rank(),
        size=mesh.size(),
        group_name=mesh.get_group().group_name,
    )


def _validate_tp_heads(num_q, num_kv, tp_size):
    """Reject head layouts that cannot give every rank whole heads."""
    if num_q % tp_size != 0:
        raise ValueError(
            f"Phi-3 TP cannot split {num_q} query heads across {tp_size} ranks"
        )
    if num_kv % tp_size != 0:
        raise ValueError(
            f"Phi-3 TP cannot split {num_kv} KV heads across {tp_size} ranks"
        )


def _validate_tp_intermediate(intermediate_size, tp_size):
    """Reject MLP widths that cannot give every rank equal gate/up rows."""
    if intermediate_size % tp_size != 0:
        raise ValueError(
            f"gate_up_proj's {intermediate_size} intermediate rows do not "
            f"divide across {tp_size} TP ranks"
        )


def _tp_slices_evenly(cfg: Any, tp_size: int) -> bool:
    """True when every rank can take whole heads and equal MLP rows."""
    return all(
        count % tp_size == 0
        for count in (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.intermediate_size,
        )
    )


def spyre_tp_replicated_linear_modules(model: Any, tp_size: int) -> set[str]:
    """Replicate o_proj/down_proj when the layout cannot be sliced per rank."""
    cfg = model.config
    if _tp_slices_evenly(cfg, tp_size):
        return set()
    warnings.warn(
        f"Phi-3 TP: {cfg.num_attention_heads} query heads, "
        f"{cfg.num_key_value_heads} KV heads and intermediate_size "
        f"{cfg.intermediate_size} do not all divide by TP size {tp_size}; "
        "running the full model on every rank",
        stacklevel=2,
    )
    return set(_output_projections(model))


def spyre_tp_cpu_replicated_modules(model: Any, tp_size: int) -> set[str]:
    """Load the fused projections whole on CPU.

    Both TP paths split them in ``prepare_for_spyre``: per-rank slicing keeps
    this rank's heads, and the full-model fallback keeps all of them.
    """
    del tp_size
    return {
        name
        for name, _ in model.named_modules()
        if name.endswith(_FUSED_MODULE_SUFFIXES)
    }


def _check_rank(rank, tp_size):
    if not 0 <= rank < tp_size:
        raise ValueError(f"TP rank must be in [0, {tp_size}), got {rank}")


def _rank_rows(weight, rank, tp_size):
    """Return an independent copy of this rank's equal share of ``weight``."""
    rows = weight.shape[0] // tp_size
    return weight[rank * rows : (rank + 1) * rows].clone()


def _local_qkv_weights(w, num_q, num_kv, head_dim, rank, tp_size):
    """Split a full fused QKV weight and keep this rank's whole heads."""
    _check_rank(rank, tp_size)
    q_dim = num_q * head_dim
    k_dim = num_kv * head_dim
    expected_rows = q_dim + 2 * k_dim
    if w.shape[0] != expected_rows:
        raise ValueError(
            f"qkv_proj must hold all {expected_rows} fused rows, got "
            f"{w.shape[0]}; it may have been sharded before the Q/K/V split"
        )
    _validate_tp_heads(num_q, num_kv, tp_size)
    return (
        _rank_rows(w[:q_dim], rank, tp_size),
        _rank_rows(w[q_dim : q_dim + k_dim], rank, tp_size),
        _rank_rows(w[q_dim + k_dim :], rank, tp_size),
    )


def _local_gate_up_weights(w, intermediate_size, rank, tp_size):
    """Split a full fused gate/up weight and keep this rank's matching rows."""
    _check_rank(rank, tp_size)
    if w.shape[0] != 2 * intermediate_size:
        raise ValueError(
            f"gate_up_proj must hold all {2 * intermediate_size} fused rows, got "
            f"{w.shape[0]}; it may have been sharded before the gate/up split"
        )
    _validate_tp_intermediate(intermediate_size, tp_size)
    return (
        _rank_rows(w[:intermediate_size], rank, tp_size),
        _rank_rows(w[intermediate_size:], rank, tp_size),
    )


def _frozen_linear(weight):
    proj = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    proj.weight = nn.Parameter(weight, requires_grad=False)
    return proj


def _split_fused_qkv(attn, num_q, num_kv, head_dim, rank=0, tp_size=1):
    """Split fused qkv_proj into this rank's q/k/v projections."""
    weights = _local_qkv_weights(
        attn.qkv_proj.weight, num_q, num_kv, head_dim, rank, tp_size
    )
    return tuple(_frozen_linear(weight) for weight in weights)


def _split_fused_gate_up(mlp, intermediate_size, rank=0, tp_size=1):
    """Split fused gate_up_proj into this rank's gate/up projections."""
    weights = _local_gate_up_weights(
        mlp.gate_up_proj.weight, intermediate_size, rank, tp_size
    )
    return tuple(_frozen_linear(weight) for weight in weights)


def _row_parallel_linear(x, proj, tp_group_name):
    """Apply an ``o_proj``/``down_proj`` whose input is already rank-local.

    Under TP, ``F.linear`` skips the ``rowwise_split_input`` hooks, which would
    split the input a second time, and the partial sums reduce inside the graph.
    """
    if tp_group_name is None:
        return proj(x)
    return spyre_compiled_all_reduce(F.linear(x, proj.weight), tp_group_name)


# ---------------------------------------------------------------------------
# Compiled block
# ---------------------------------------------------------------------------


def _make_compiled_block(
    layer,
    q_proj,
    k_proj,
    v_proj,
    gate_proj,
    up_proj,
    head_dim,
    tp_group_name=None,
    runtime=None,
):
    """Compiled block for Phi-3. Full head_dim RoPE via identity-padded freqs."""
    input_ln = layer.input_layernorm
    post_attn_ln = layer.post_attention_layernorm
    down_proj = layer.mlp.down_proj
    act_fn = layer.mlp.activation_fn
    o_proj = layer.self_attn.o_proj
    scaling = layer.self_attn.scaling
    attention = (
        DenseAttention(scaling)
        if runtime is None
        else runtime.attention(layer.self_attn, head_size=head_dim)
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
        h = input_ln(hidden_states)
        bsz, seq_len, _ = h.shape

        # Separate Q/K/V projections (split at prepare time)
        q = q_proj(h).view(bsz, seq_len, -1, head_dim).transpose(1, 2)
        k = k_proj(h).view(bsz, seq_len, -1, head_dim).transpose(1, 2)
        v = v_proj(h).view(bsz, seq_len, -1, head_dim).transpose(1, 2)

        # RoPE on full head_dim — identity-padded freqs pass through
        # non-rotated dims unchanged
        if isinstance(selected_freqs, tuple):
            q, k = apply_rotary_pos_emb(q, k, *selected_freqs)
        else:
            q = apply_rope_matmul(q, selected_freqs)
            k = apply_rope_matmul(k, selected_freqs)

        attn_out, key_cache, value_cache = attention(
            q, k, v, attn_mask, key_cache, value_cache, cache_index
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = _row_parallel_linear(attn_out, o_proj, tp_group_name)

        h = residual + attn_out

        # MLP with pre-split gate/up
        residual = h
        h = post_attn_ln(h)
        h = _row_parallel_linear(
            act_fn(gate_proj(h)) * up_proj(h), down_proj, tp_group_name
        )
        h = residual + h

        return h, key_cache, value_cache

    return compile_block(block_forward, runtime)


# ---------------------------------------------------------------------------
# Forward / prepare / load / generate
# ---------------------------------------------------------------------------


def _run_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Phi-3 backbone: embedding, blocks, norm."""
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
    """Phi-3 causal-LM forward: backbone + LM head."""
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


def prepare_for_spyre(model: Any, *, runtime=None) -> None:
    """Apply Spyre adaptations to Phi-3 model in-place."""
    cfg = model.config
    hd = cfg.hidden_size // cfg.num_attention_heads

    # RoPE reshape [B,L,H,2,D/2] needs D/2 >= BLOCK_SIZE (one Spyre stick).
    # head_dim < 2*BLOCK_SIZE (e.g. Phi-3.5-mini: 96) produces an unaligned
    # stick expression the compiler rejects. Pad Q/K/V/O up to the next
    # multiple of 2*BLOCK_SIZE (96 -> 128). Phi-4-mini (head_dim=128) needs
    # no padding. work_hd is the head_dim used everywhere downstream.
    stick_aligned = ((hd + 2 * BLOCK_SIZE - 1) // (2 * BLOCK_SIZE)) * (2 * BLOCK_SIZE)
    padded_head_dim = stick_aligned if stick_aligned > hd else None
    work_hd = padded_head_dim or hd

    # KV caches are sized from _spyre_head_dim (see hf_common.kv_cache_shapes).
    # The compiled block writes work_hd-wide K/V, so the cache must match.
    model._spyre_head_dim = work_hd

    # Identity-pad rotary frequencies to match the permuted, stick-aligned Q/K
    # halves. External runtimes keep the frozen matrix cache for device indexing.
    rope_factory = (
        make_cpu_rotary_embedding if runtime is None else PrecomputedRotaryEmbedding
    )
    model._spyre_rope = rope_factory(
        get_backbone(model).rotary_emb, padded_head_dim=work_hd
    )

    if runtime is None:
        prepare_lm_head_for_spyre(model)

    tp = _tp_placement(model)
    num_q = cfg.num_attention_heads
    num_kv = cfg.num_key_value_heads
    local_q = num_q // tp.size
    local_kv = num_kv // tp.size

    # Align partial rotary pairs with full-head halves for both native and
    # matrix RoPE. Q·K^T is invariant under the shared Q/K permutation.
    # Computed on the original head_dim; stick padding (below) happens after.
    prf = (cfg.rope_parameters or {}).get("partial_rotary_factor", 1.0)
    rope_dim = int(prf * hd)
    rope_perm = rope_dim_permutation(hd, rope_dim) if rope_dim != hd else None

    # Split fused weights, register as submodules
    model._spyre_q_projs = nn.ModuleList()
    model._spyre_k_projs = nn.ModuleList()
    model._spyre_v_projs = nn.ModuleList()
    model._spyre_gate_projs = nn.ModuleList()
    model._spyre_up_projs = nn.ModuleList()

    for layer in get_backbone(model).layers:
        q, k, v = _split_fused_qkv(layer.self_attn, num_q, num_kv, hd, tp.rank, tp.size)
        if rope_perm is not None:
            permute_proj_for_rope(q, local_q, hd, rope_perm)
            permute_proj_for_rope(k, local_kv, hd, rope_perm)
        if padded_head_dim is not None:
            # Interleave-pad Q/K (RoPE layout), end-pad V, input-pad O.
            q = pad_qk_proj_for_rope(q, local_q, hd, padded_head_dim)
            k = pad_qk_proj_for_rope(k, local_kv, hd, padded_head_dim)
            v = _pad_proj_output_simple(v, local_kv, hd, padded_head_dim)
            # The TP loader may already have placed this shard on Spyre.
            layer.self_attn.o_proj = _pad_proj_input_simple(
                layer.self_attn.o_proj.to("cpu"), local_q, hd, padded_head_dim
            )
        model._spyre_q_projs.append(q)
        model._spyre_k_projs.append(k)
        model._spyre_v_projs.append(v)

        gate, up = _split_fused_gate_up(
            layer.mlp, cfg.intermediate_size, tp.rank, tp.size
        )
        model._spyre_gate_projs.append(gate)
        model._spyre_up_projs.append(up)

        if tp.size > 1 or _is_cpu_replicated(layer.self_attn.qkv_proj):
            # Whole on every rank and unused from here on: keep them off Spyre.
            layer.self_attn.qkv_proj = None
            layer.mlp.gate_up_proj = None

    if tp.size > 1:
        # kv_cache_shapes falls back to the global config count without a k_proj.
        model._spyre_kv_shapes = [
            (local_kv, work_hd, work_hd) for _ in get_backbone(model).layers
        ]

    model._spyre_compiled_blocks = [
        _make_compiled_block(layer, qp, kp, vp, gp, up, work_hd, tp.group_name, runtime)
        for layer, qp, kp, vp, gp, up in zip(
            get_backbone(model).layers,
            model._spyre_q_projs,
            model._spyre_k_projs,
            model._spyre_v_projs,
            model._spyre_gate_projs,
            model._spyre_up_projs,
        )
    ]
    model._spyre_compiled_norm = compile_block(get_backbone(model).norm, runtime)
