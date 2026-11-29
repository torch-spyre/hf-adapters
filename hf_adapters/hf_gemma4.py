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
HuggingFace Transformers adapter for Gemma 4 causal-LM models on Spyre.

Targets the **12B / 31B dense** variants and the **E2B / E4B E-variants**
(``model_type`` ``gemma4_text`` / ``gemma4``); the E-variant per-layer
embeddings and KV-sharing are handled below (see "E-variant support"). Gemma 4
departs from the standard GQA decoder (``hf_qwen2`` etc.)
in several ways, so it gets a custom compiled block rather than reusing
``make_standard_gqa_block``:

- **Local / global alternating attention.** ``config.layer_types`` mixes
  ``sliding_attention`` (4 of every 5 layers) with ``full_attention``. Each
  type carries its own RoPE *and its own head_dim* (sliding ``head_dim``,
  global ``global_head_dim``), so the two layer types use different KV-cache
  shapes — see ``model._spyre_kv_shapes`` and ``hf_common.allocate_kv_caches``.
- **Partial rotary on global layers.** The global RoPE is "proportional" with
  ``partial_rotary_factor=0.25`` (theta 1e6); HF builds an ``inv_freq`` of
  length ``global_head_dim/2`` whose tail is zeros, so those dims rotate by
  angle 0 (identity). The existing ``PrecomputedRotaryEmbedding`` /
  ``apply_rope_matmul`` handle that unchanged — no special casing needed.
  Sliding layers use full rotary (theta 1e4) over ``head_dim``.
- **Q / K / V RMSNorm.** Per-head RMSNorm on Q and K (scaled) and on V
  (``with_scale=False``), applied before RoPE. The norms run in the compiled
  block.
- **K == V on global layers** (12B ``attention_k_eq_v=true``). Global layers
  have no ``v_proj``; V is the *raw* ``k_proj`` output (pre-k_norm, pre-RoPE)
  reshaped to the KV-head layout, then passed through ``v_norm`` (matching
  stock HF, which applies ``v_norm`` to the aliased value tensor). Sliding
  layers keep a separate V.
- **Embedding scaling.** ``embed_tokens`` multiplies by ``sqrt(hidden_size)``
  (``Gemma4TextScaledWordEmbedding``); this is part of the loaded module and
  runs as-is.
- **"Sandwich" norms.** Four norms per layer: ``input_layernorm`` (pre-attn),
  ``post_attention_layernorm`` (applied to the *attn output* before the
  residual add), ``pre_feedforward_layernorm`` (pre-MLP), and
  ``post_feedforward_layernorm`` (applied to the *MLP output* before the
  residual add). Unlike the 2-norm pre-norm of standard GQA.
- **Per-layer scalar.** Each decoder layer multiplies its output by a learned
  ``layer_scalar`` buffer (init 1.0).
- **Unscaled attention.** ``Gemma4TextAttention.scaling == 1.0`` — Q·Kᵀ is NOT
  divided by ``sqrt(head_dim)``. SDPA is called with ``scale=1.0``.
- **Large vocab + logit softcap.** 262K vocab → stick-padded LM head (like
  ``hf_phi3``); ``final_logit_softcapping`` (30.0) applies a
  ``cap * tanh(logits / cap)`` after the head.

E-variant support (E2B / E4B): the two E-variant features are handled here:

- **Per-Layer Embeddings (PLE).** E-variants inject a per-layer residual after
  the MLP: ``embed_tokens_per_layer`` + a projected/normed context term, gated
  and added back per layer (``_compute_per_layer_inputs`` plus the compiled
  decoder tail), mirroring stock ``get_per_layer_inputs`` /
  ``project_per_layer_inputs``. Gated off (``has_ple=False``) for the dense 12B/31B
  variants, which carry no PLE submodules.
- **KV-sharing across layers.** The trailing ``num_kv_shared_layers`` layers
  reuse the KV cache of the nearest preceding non-shared layer of the same
  ``layer_type`` (stock ``store_full_length_kv`` semantics), so they run a lean
  Q-only block (no k/v proj, no cache write) against that producer's cache — see
  ``_shared_producer_map`` and the ``shared`` kind of ``Gemma4Block``.

The MoE 26B-A4B variant is handled by the sibling ``hf_gemma4_moe`` adapter,
which reuses this module's attention-side setup and forward driver.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained("google/gemma-4-12B-it")
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh

from hf_adapters.hf_common import (
    InvFreqShim,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedModelError,
    _projection_head_count,
    add_causal_sliding_window_band,
    apply_rope_matmul,
    embed_text_tokens,
    get_backbone,
    kv_cache_update,
    optional_spyre_config_patch,
    prepare_lm_head_for_spyre,
    query_validity_mask,
    run_lm_head,
    text_config,
)
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_REPLICATED,
    SPYRE_REPLICATED_LINEAR,
    SPYRE_ROWWISE,
    grouped_kv_projection_modules,
    spyre_compiled_all_reduce,
)
from hf_adapters.swa_attention import (
    SlidingWindowCache,
    allocate_swa_caches,
    anchored_step,
    compact_sliding_buffers,
    fit_attention_mask,
    physical_cache_capacity,
    prefill_ring_step,
    rebind_shared_caches,
    roll_sliding_buffers,
    sliding_window_attention,
    valid_start_for,
)


def _gemma4_backbone(model):
    """Return the Gemma 4 text decoder backbone.

    ``AutoModelForCausalLM`` loads the *as-published* multimodal model
    (``Gemma4ForConditionalGeneration`` / ``Gemma4UnifiedForConditionalGeneration``)
    whose text decoder is nested at ``model.model.language_model`` (a
    ``Gemma4TextModel`` / ``Gemma4UnifiedTextModel`` with ``layers``,
    ``embed_tokens``, ``norm``, ``rotary_emb``). The shared ``get_backbone``
    descends into ``.language_model`` for exactly this case; this wrapper names
    the intent. The ``lm_head`` stays at the top level (``model.lm_head``),
    matching where ``pad_lm_head`` looks.
    """
    return get_backbone(model)


def spyre_tp_grouped_colwise_modules(model, tp_size):
    """Return K/V projections that need replication within rank groups.

    HF's colwise plan splits a projection's output dimension evenly across TP
    ranks. That is only a valid attention shard when every rank receives an
    integral number of ``head_dim``-wide heads. Gemma 4 A4B's full-attention
    layers have two 512-wide KV heads, for example, so TP=4 would otherwise
    produce invalid 256-wide half-heads. Instead, shard those projections into
    two whole heads and replicate each head across its two corresponding ranks.
    """
    backbone = _gemma4_backbone(model)
    cfg = text_config(model.config)
    return grouped_kv_projection_modules(
        model,
        (
            (layer.self_attn, layer_cfg.head_dim)
            for layer, layer_cfg in zip(backbone.layers, cfg.per_layer_config)
        ),
        tp_size,
    )


def _gemma4_rms_norm(hidden_states, weight, eps):
    x = hidden_states.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    normed = (x * torch.rsqrt(variance + eps)).to(hidden_states.dtype)
    return normed if weight is None else normed * weight


_compiled_gemma4_rms_norm = torch.compile(_gemma4_rms_norm, dynamic=False)


def _compute_per_layer_inputs(model, inputs_embeds, input_ids):
    """Compute the combined Per-Layer Embeddings tensor, or None if the model
    has no PLE. Mirrors stock ``Gemma4TextModel.get_per_layer_inputs`` +
    ``project_per_layer_inputs`` (transformers ``modeling_gemma4``).

    Returns ``[B, S, num_hidden_layers, hidden_size_per_layer_input]``.
    """
    backbone = _gemma4_backbone(model)
    if not getattr(backbone, "hidden_size_per_layer_input", 0):
        return None

    cfg = text_config(model.config)
    ple_dim = cfg.hidden_size_per_layer_input
    n_layers = cfg.num_hidden_layers

    # Token-identity component (scaled embedding already applies sqrt(ple_dim)).
    token_identity = backbone.embed_tokens_per_layer(input_ids).reshape(
        *input_ids.shape, n_layers, ple_dim
    )
    # Context component: project the main embeds, scale, reshape, RMSNorm.
    context = backbone.per_layer_model_projection(inputs_embeds)
    context = context * backbone.per_layer_model_projection_scale
    context = context.reshape(*inputs_embeds.shape[:-1], n_layers, ple_dim)
    context = backbone.per_layer_projection_norm(context)

    return (context + token_identity) * backbone.per_layer_input_scale


def _offset_zero_per_layer_input(per_layer_inputs, layer_index):
    """Copy one PLE layer slice into fresh, offset-zero storage.

    This does not copy a KV cache. ``contiguous()`` is insufficient here: a
    decode slice has shape ``[B, 1, ple_dim]``, so PyTorch considers it
    contiguous even though it retains the parent tensor's nonzero storage
    offset. ``clone()`` always materializes the small PLE slice and therefore
    also covers the singleton decode shape.
    """
    return per_layer_inputs[:, :, layer_index, :].clone()


def _shared_producer_map(cfg):
    """For each layer, the producer layer index whose KV a shared layer reuses.

    Shared layers are the last ``num_kv_shared_layers`` layers; each reuses the
    KV of the nearest preceding NON-shared layer of the same ``layer_type``
    (stock Gemma4 ``store_full_length_kv`` semantics). Non-shared layers map to
    ``None``. Returns ``producer_of``.
    """
    n = cfg.num_hidden_layers
    n_shared = getattr(cfg, "num_kv_shared_layers", 0)
    first = n - n_shared
    layer_types = cfg.layer_types
    producer_of = [None] * n
    if n_shared <= 0:
        return producer_of
    # Last non-shared layer index per type (only layers before `first` produce).
    last_by_type = {}
    for i in range(first):
        last_by_type[layer_types[i]] = i
    for i in range(first, n):
        p = last_by_type.get(layer_types[i])
        assert p is not None, (
            f"Gemma 4 KV-share: shared layer {i} (type {layer_types[i]}) has no "
            "same-type producer before the KV-share boundary."
        )
        producer_of[i] = p
    return producer_of


def _query_row_mask(h, attn_mask):
    """Return a multiplier that is zero for fully masked query rows.

    Under ``hf_common.generate``'s block-padded prefill, a short prompt is
    left-padded to a ``BLOCK_SIZE`` multiple. The leading pad query rows attend
    to *no* key (their whole mask row contains only the finite mask fill value),
    so their output is discarded
    downstream — but they still flow through the decoder and write K/V into the
    padded cache slots. On Gemma 4 that is fatal: the ``<pad>`` (id 0) embedding
    RMSNorms to a large-magnitude activation whose MLP ``gate*up`` product
    overflows **fp16** to ``+inf`` (real rows peak two orders of magnitude
    lower), and the sandwich ``post_feedforward_layernorm`` then computes
    ``inf * rsqrt(inf) = inf * 0 = NaN``. That NaN is written as K/V at the pad
    cache positions; because ``NaN + (-inf) = NaN`` (an additive mask cannot
    suppress a NaN score), the *next* layer's real query rows pick it up through
    SDPA and every real-token logit goes NaN — ``generate`` then emits all
    ``<pad>``. (A mask fix cannot help: the poison is a NaN *key*, not a masking
    error.)

    The mask builder uses a finite negative sentinel rather than ``-inf``.
    Consequently SDPA can produce a nonzero result for an invalid query even
    when its input embedding is zero. The caller therefore applies this mask
    before the first block and after every block, keeping invalid rows (and the
    K/V they write in the following layer) neutral throughout the decoder.
    Valid query rows always contain at least one zero-valued, attendable entry.

    A chunked causal mask's builder derives row validity from its padding
    boundary without reading the full mask. Other masks use a compiled device
    comparison and reduction.
    """
    # attn_mask: [B, 1, S, cache_len]. Allowed entries are exactly zero;
    # disallowed entries use the finite value returned by _mask_fill_value.
    builder = getattr(attn_mask, "_spyre_chunked_prefill_builder", None)
    if builder is not None:
        live_rows = builder.live_query_rows(
            attn_mask._spyre_chunked_prefill_query_start
        ).to(h.dtype)
    else:
        live_rows = query_validity_mask(attn_mask).to(h.dtype)
    return live_rows.to(h.device)[:, :, None]


def _patch_gemma4_rmsnorm(rmsnorm_cls):
    """Patch Gemma 4 RMSNorm for Spyre."""

    def _forward_fp16(self, hidden_states):
        if hidden_states.device.type == "spyre":
            weight = self.weight if self.with_scale else None
            # When a parent region is already being traced, expose the RMSNorm
            # operations directly to that graph. A standalone eager module call
            # needs the whole upcast/reduction/downcast chain compiled together
            # so the DL16<->fp32 staggered element arrangement is preserved.
            if torch.compiler.is_compiling():
                return _gemma4_rms_norm(hidden_states, weight, self.eps)
            return _compiled_gemma4_rms_norm(hidden_states, weight, self.eps)
        # CPU path: fp32 for numerical parity with stock HF.
        xf = hidden_states.float()
        variance = (xf * xf).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + self.eps)
        if self.with_scale:
            xf = xf * self.weight.float()
        return xf.type_as(hidden_states)

    rmsnorm_cls.forward = _forward_fp16


class Gemma4Attention(nn.Module):
    """Attention executed by the dense Gemma 4 Spyre adapter path.

    On global ``attention_k_eq_v`` layers (``is_kv_eq_v=True``) there is no
    ``v_proj``: V is the raw ``k_proj`` output (before k_norm and RoPE) put
    through ``v_norm``, mirroring stock HF.
    """

    def __init__(
        self,
        attn,
        num_q_heads,
        num_kv_heads,
        head_dim,
        is_kv_eq_v,
        is_sliding=False,
        window_size=None,
        swa_mode=None,
        is_causal=True,
    ):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj  # None when is_kv_eq_v
        self.o_proj = attn.o_proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.v_norm = attn.v_norm
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.is_kv_eq_v = is_kv_eq_v
        self.scaling = attn.scaling  # 1.0 for Gemma 4
        self.is_sliding = is_sliding
        self.window_size = window_size
        self.swa_mode = swa_mode
        self.is_causal = is_causal

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(
            bsz, seq_len, self.num_q_heads, self.head_dim
        )
        k_lin = self.k_proj(hidden_states).view(
            bsz, seq_len, self.num_kv_heads, self.head_dim
        )

        if self.is_kv_eq_v:
            v = _gemma4_rms_norm(k_lin, None, self.v_norm.eps).transpose(1, 2)
        else:
            v = self.v_proj(hidden_states).view(
                bsz, seq_len, self.num_kv_heads, self.head_dim
            )
            v = _gemma4_rms_norm(v, None, self.v_norm.eps).transpose(1, 2)

        q = _gemma4_rms_norm(q, self.q_norm.weight, self.q_norm.eps).transpose(1, 2)
        k = _gemma4_rms_norm(k_lin, self.k_norm.weight, self.k_norm.eps).transpose(1, 2)
        q = apply_rope_matmul(q, selected_freqs).contiguous()
        k = apply_rope_matmul(k, selected_freqs).contiguous()
        key_cache, value_cache = kv_cache_update(
            k, v, key_cache, value_cache, cache_index
        )
        if self.is_sliding and self.swa_mode is not None:
            attn_out = sliding_window_attention(
                q,
                key_cache,
                value_cache,
                attn_mask,
                window_size=self.window_size,
                is_causal=self.is_causal,
                scale=self.scaling,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                key_cache,
                value_cache,
                attn_mask=attn_mask,
                dropout_p=0.0,
                scale=self.scaling,
                enable_gqa=True,
            )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), key_cache, value_cache


class Gemma4Block(nn.Module):
    """Registered writer or KV-sharing Gemma 4 decoder block."""

    def __init__(
        self,
        layer,
        kind,
        num_q_heads,
        num_kv_heads,
        head_dim,
        is_kv_eq_v,
        has_ple,
    ):
        super().__init__()
        if kind not in ("writer", "shared"):
            raise ValueError(f"Unsupported Gemma 4 block kind: {kind!r}")
        self.kind = kind

        if kind == "writer":
            self.self_attn = Gemma4Attention(
                layer.self_attn,
                num_q_heads,
                num_kv_heads,
                head_dim,
                is_kv_eq_v,
            )
        else:
            # A shared block runs lean Q-only attention against its producer's KV
            # cache: it has no K/V projections or norms and never updates a cache.
            attn = layer.self_attn
            self.q_proj = attn.q_proj
            self.q_norm = attn.q_norm
            self.o_proj = attn.o_proj
            self.scaling = attn.scaling
            self.num_q_heads = num_q_heads
            self.head_dim = head_dim

        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.post_feedforward_layernorm = layer.post_feedforward_layernorm
        self.register_buffer(
            "layer_scalar",
            layer.layer_scalar,
            persistent="layer_scalar" not in layer._non_persistent_buffers_set,
        )
        # E-variant per-layer-embedding submodules (absent on dense 12B/31B).
        self.has_ple = has_ple
        if has_ple:
            self.per_layer_input_gate = layer.per_layer_input_gate
            self.per_layer_projection = layer.per_layer_projection
            self.post_per_layer_input_norm = layer.post_per_layer_input_norm
        self.train(layer.training)

    # This module intentionally owns state without implementing forward(). The
    # shared compiled executor receives its tensors explicitly so structurally
    # identical layers reuse one graph. An eager forward could delegate to that
    # same functional executor in the future without duplicating block semantics.


@dataclass(frozen=True)
class _Gemma4BlockSpec:
    kind: str
    layer_type: str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    activation: str
    is_kv_eq_v: bool
    attention_bias: bool
    tp_group_name: str | None
    has_ple: bool
    ple_dim: int
    scaling: float
    input_norm_eps: float
    q_norm_eps: float
    k_norm_eps: float
    v_norm_eps: float
    post_attention_norm_eps: float
    pre_feedforward_norm_eps: float
    post_feedforward_norm_eps: float
    post_ple_norm_eps: float
    swa_mode: str | None
    window_size: int
    swa_is_causal: bool


def _gemma4_mlp_activation(hidden_states):
    return F.gelu(hidden_states, approximate="tanh")


def _linear_weight(linear, name):
    if linear.bias is not None:
        raise ValueError(f"Gemma 4 {name} bias is not supported")
    return linear.weight


def _block_kind_and_attention(block):
    if not isinstance(block, Gemma4Block):
        raise TypeError(f"Unsupported Gemma 4 block type: {type(block).__name__}")
    kind = block.kind
    if kind == "writer":
        return kind, block.self_attn
    if kind == "shared":
        return kind, block
    raise ValueError(f"Unsupported Gemma 4 block kind: {kind!r}")


def _block_state(block):
    kind, attn = _block_kind_and_attention(block)
    if kind == "writer":
        state = [attn.q_proj.weight, attn.k_proj.weight]
        if attn.q_proj.bias is not None:
            state.extend([attn.q_proj.bias, attn.k_proj.bias])
        if not attn.is_kv_eq_v:
            state.append(attn.v_proj.weight)
            if attn.v_proj.bias is not None:
                state.append(attn.v_proj.bias)
        state.append(attn.o_proj.weight)
        if attn.o_proj.bias is not None:
            state.append(attn.o_proj.bias)
        state.extend([attn.q_norm.weight, attn.k_norm.weight])
    else:
        state = [attn.q_proj.weight]
        if attn.q_proj.bias is not None:
            state.append(attn.q_proj.bias)
        state.append(attn.o_proj.weight)
        if attn.o_proj.bias is not None:
            state.append(attn.o_proj.bias)
        state.append(attn.q_norm.weight)

    state.extend(
        [
            _linear_weight(block.mlp.gate_proj, "gate_proj"),
            _linear_weight(block.mlp.up_proj, "up_proj"),
            _linear_weight(block.mlp.down_proj, "down_proj"),
            block.input_layernorm.weight,
            block.post_attention_layernorm.weight,
            block.pre_feedforward_layernorm.weight,
            block.post_feedforward_layernorm.weight,
        ]
    )
    if block.has_ple:
        state.extend(
            [
                _linear_weight(block.per_layer_input_gate, "per_layer_input_gate"),
                _linear_weight(block.per_layer_projection, "per_layer_projection"),
                block.post_per_layer_input_norm.weight,
            ]
        )
    state.append(block.layer_scalar)
    return tuple(state)


def _finish_block(
    spec: _Gemma4BlockSpec,
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    o_weight: torch.Tensor,
    o_bias: torch.Tensor | None,
    post_attn_norm_weight: torch.Tensor,
    pre_ffn_norm_weight: torch.Tensor,
    post_ffn_norm_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    ple_gate_weight: torch.Tensor | None,
    ple_projection_weight: torch.Tensor | None,
    post_ple_norm_weight: torch.Tensor | None,
    layer_scalar: torch.Tensor,
    per_layer_input: torch.Tensor | None,
    query_row_mask: torch.Tensor | None,
    rms_norm: Callable[
        [torch.Tensor, torch.Tensor | None, float], torch.Tensor
    ] = _gemma4_rms_norm,
) -> torch.Tensor:
    # These functional linears bypass the Transformers module hooks which
    # normally complete a rowwise projection. Reduce the rank-local partial
    # sums explicitly, before adding a replicated bias or residual.
    attn_out = F.linear(attn_out, o_weight)
    if spec.tp_group_name is not None:
        attn_out = spyre_compiled_all_reduce(attn_out, spec.tp_group_name)
    if o_bias is not None:
        attn_out = attn_out + o_bias
    h = residual + rms_norm(
        attn_out, post_attn_norm_weight, spec.post_attention_norm_eps
    )

    residual = h
    h = rms_norm(h, pre_ffn_norm_weight, spec.pre_feedforward_norm_eps)
    h = _gemma4_mlp_activation(F.linear(h, gate_weight)) * F.linear(h, up_weight)
    h = F.linear(h, down_weight)
    if spec.tp_group_name is not None:
        h = spyre_compiled_all_reduce(h, spec.tp_group_name)
    h = residual + rms_norm(h, post_ffn_norm_weight, spec.post_feedforward_norm_eps)
    if spec.has_ple:
        assert ple_gate_weight is not None and ple_projection_weight is not None
        assert per_layer_input is not None
        residual = h
        h = F.gelu(F.linear(h, ple_gate_weight), approximate="tanh")
        h = h * per_layer_input
        h = F.linear(h, ple_projection_weight)
        h = rms_norm(h, post_ple_norm_weight, spec.post_ple_norm_eps)
        h = residual + h
    h = h * layer_scalar
    if query_row_mask is not None:
        h = h * query_row_mask
    return h


def _make_block_forward(
    spec: _Gemma4BlockSpec,
    *,
    rms_norm: Callable[
        [torch.Tensor, torch.Tensor | None, float], torch.Tensor
    ] = _gemma4_rms_norm,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a shared executor, allowing model-specific RMSNorm cast ordering."""

    def forward(
        state: tuple[torch.Tensor, ...],
        hidden_states: torch.Tensor,
        selected_freqs: torch.Tensor,
        attn_mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_index: torch.Tensor | None,
        per_layer_input: torch.Tensor | None,
        query_row_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = 0
        q_bias: torch.Tensor | None
        k_bias: torch.Tensor | None
        if spec.kind == "writer":
            q_weight, k_weight = state[pos : pos + 2]
            pos += 2
            if spec.attention_bias:
                q_bias, k_bias = state[pos : pos + 2]
                pos += 2
            else:
                q_bias = k_bias = None
            if spec.is_kv_eq_v:
                v_weight = v_bias = None
            else:
                v_weight = state[pos]
                pos += 1
                if spec.attention_bias:
                    v_bias = state[pos]
                    pos += 1
                else:
                    v_bias = None
        else:
            q_weight = state[pos]
            pos += 1
            if spec.attention_bias:
                q_bias = state[pos]
                pos += 1
            else:
                q_bias = None

        o_weight = state[pos]
        pos += 1
        if spec.attention_bias:
            o_bias = state[pos]
            pos += 1
        else:
            o_bias = None
        if spec.kind == "writer":
            q_norm_weight, k_norm_weight = state[pos : pos + 2]
            pos += 2
        else:
            q_norm_weight = state[pos]
            pos += 1
        gate_weight, up_weight, down_weight = state[pos : pos + 3]
        pos += 3
        input_norm_weight, post_attn_norm_weight = state[pos : pos + 2]
        pos += 2
        pre_ffn_norm_weight, post_ffn_norm_weight = state[pos : pos + 2]
        pos += 2
        ple_gate_weight = ple_projection_weight = post_ple_norm_weight = None
        if spec.has_ple:
            ple_gate_weight, ple_projection_weight, post_ple_norm_weight = state[
                pos : pos + 3
            ]
            pos += 3
        layer_scalar = state[pos]

        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        h = rms_norm(hidden_states, input_norm_weight, spec.input_norm_eps)
        q = F.linear(h, q_weight, q_bias).view(
            bsz, seq_len, spec.num_q_heads, spec.head_dim
        )
        q = rms_norm(q, q_norm_weight, spec.q_norm_eps).transpose(1, 2)

        if spec.kind == "writer":
            k_lin = F.linear(h, k_weight, k_bias).view(
                bsz, seq_len, spec.num_kv_heads, spec.head_dim
            )
            if spec.is_kv_eq_v:
                v = rms_norm(k_lin, None, spec.v_norm_eps).transpose(1, 2)
            else:
                assert v_weight is not None
                v = F.linear(h, v_weight, v_bias).view(
                    bsz, seq_len, spec.num_kv_heads, spec.head_dim
                )
                v = rms_norm(v, None, spec.v_norm_eps).transpose(1, 2)
            q = apply_rope_matmul(q, selected_freqs).contiguous()
            k = apply_rope_matmul(
                rms_norm(k_lin, k_norm_weight, spec.k_norm_eps).transpose(1, 2),
                selected_freqs,
            ).contiguous()
            key_cache, value_cache = kv_cache_update(
                k, v, key_cache, value_cache, cache_index
            )
        else:
            q = apply_rope_matmul(q, selected_freqs)

        if spec.layer_type == "sliding_attention" and spec.swa_mode is not None:
            attn_out = sliding_window_attention(
                q,
                key_cache,
                value_cache,
                attn_mask,
                window_size=spec.window_size,
                is_causal=spec.swa_is_causal,
                scale=spec.scaling,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                key_cache,
                value_cache,
                attn_mask=attn_mask,
                dropout_p=0.0,
                scale=spec.scaling,
                enable_gqa=True,
            )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        h = _finish_block(
            spec,
            residual,
            attn_out,
            o_weight,
            o_bias,
            post_attn_norm_weight,
            pre_ffn_norm_weight,
            post_ffn_norm_weight,
            gate_weight,
            up_weight,
            down_weight,
            ple_gate_weight,
            ple_projection_weight,
            post_ple_norm_weight,
            layer_scalar,
            per_layer_input,
            query_row_mask,
            rms_norm,
        )
        return h, key_cache, value_cache

    return forward


def _block_spec(
    block: Gemma4Block,
    layer_type: str,
    window_size: int,
    swa_mode: str | None,
    swa_is_causal: bool,
) -> _Gemma4BlockSpec:
    kind, attn = _block_kind_and_attention(block)
    if kind == "writer":
        num_kv_heads = attn.num_kv_heads
        is_kv_eq_v = attn.is_kv_eq_v
        k_norm_eps = attn.k_norm.eps
        v_norm_eps = attn.v_norm.eps
    else:
        num_kv_heads = 0
        is_kv_eq_v = False
        k_norm_eps = 0.0
        v_norm_eps = 0.0
    activation = block.mlp.config.hidden_activation
    if activation != "gelu_pytorch_tanh":
        raise SpyreUnsupportedModelError(
            "Gemma 4 checkpoints must use hidden_activation='gelu_pytorch_tanh'; "
            f"got {activation!r}"
        )
    attention_bias = attn.q_proj.bias is not None
    attention_projections = [attn.q_proj, attn.o_proj]
    if kind == "writer":
        attention_projections.append(attn.k_proj)
        if not is_kv_eq_v:
            attention_projections.append(attn.v_proj)
    if any(
        (projection.bias is not None) != attention_bias
        for projection in attention_projections
    ):
        raise ValueError(
            "Gemma 4 attention projections must use a consistent bias setting"
        )
    ple_dim = block.per_layer_input_gate.out_features if block.has_ple else 0
    post_ple_eps = block.post_per_layer_input_norm.eps if block.has_ple else 0.0
    scaled_norms = [
        ("input_layernorm", block.input_layernorm),
        ("q_norm", attn.q_norm),
        ("post_attention_layernorm", block.post_attention_layernorm),
        ("pre_feedforward_layernorm", block.pre_feedforward_layernorm),
        ("post_feedforward_layernorm", block.post_feedforward_layernorm),
    ]
    if kind == "writer":
        scaled_norms.append(("k_norm", attn.k_norm))
    if block.has_ple:
        scaled_norms.append(
            ("post_per_layer_input_norm", block.post_per_layer_input_norm)
        )
    unscaled = [name for name, norm in scaled_norms if not norm.with_scale]
    if unscaled:
        raise SpyreUnsupportedModelError(
            "Gemma 4 requires scaled RMSNorm for " + ", ".join(unscaled)
        )
    if kind == "writer" and attn.v_norm.with_scale:
        raise SpyreUnsupportedModelError(
            "Gemma 4 requires an unscaled RMSNorm for v_norm"
        )

    # Transformers normally all-reduces rowwise projections in module output
    # hooks. The compiled executor uses their weights through F.linear instead,
    # so carry the process-group name into the graph and reduce explicitly.
    rowwise_projections = (attn.o_proj, block.mlp.down_proj)
    device_meshes: list[DeviceMesh | None] = [
        getattr(projection, "_hf_device_mesh", None)
        for projection in rowwise_projections
    ]
    plans: list[str | None] = [
        getattr(projection, "_hf_tp_plan", None) for projection in rowwise_projections
    ]
    tp_group_name: str | None
    if all(plan in (None, SPYRE_REPLICATED, SPYRE_REPLICATED_LINEAR) for plan in plans):
        # Explicit empty plans still attach a mesh for replicated placement.
        # These weights are complete; reducing their outputs would scale them
        # by the TP degree.
        tp_group_name = None
    else:
        if any(mesh is None for mesh in device_meshes):
            raise ValueError(
                "Gemma 4 TP requires both o_proj and down_proj on a device mesh"
            )
        if any(plan != SPYRE_ROWWISE for plan in plans):
            raise ValueError(
                "Gemma 4 compiled TP requires matching rowwise or replicated "
                "o_proj and down_proj"
            )
        group_names = [
            mesh.get_group().group_name for mesh in device_meshes if mesh is not None
        ]
        if group_names[0] != group_names[1]:
            raise ValueError("Gemma 4 o_proj and down_proj must use the same TP group")
        tp_group_name = group_names[0]

    # Gemma 4's base TP plan deliberately omits the PLE projections. The
    # adapter's plan completion therefore replicates them, and unlike o_proj
    # and down_proj their functional calls need no collective.
    if block.has_ple and tp_group_name is not None:
        ple_projections = (
            block.per_layer_input_gate,
            block.per_layer_projection,
        )
        if any(
            getattr(projection, "_hf_tp_plan", None) != SPYRE_REPLICATED_LINEAR
            for projection in ple_projections
        ):
            raise ValueError("Gemma 4 PLE projections must be replicated for TP")
    return _Gemma4BlockSpec(
        kind=kind,
        layer_type=layer_type,
        num_q_heads=attn.num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=attn.head_dim,
        intermediate_size=block.mlp.gate_proj.out_features,
        activation=activation,
        is_kv_eq_v=is_kv_eq_v,
        attention_bias=attention_bias,
        tp_group_name=tp_group_name,
        has_ple=block.has_ple,
        ple_dim=ple_dim,
        scaling=attn.scaling,
        input_norm_eps=block.input_layernorm.eps,
        q_norm_eps=attn.q_norm.eps,
        k_norm_eps=k_norm_eps,
        v_norm_eps=v_norm_eps,
        post_attention_norm_eps=block.post_attention_layernorm.eps,
        pre_feedforward_norm_eps=block.pre_feedforward_layernorm.eps,
        post_feedforward_norm_eps=block.post_feedforward_layernorm.eps,
        post_ple_norm_eps=post_ple_eps,
        swa_mode=swa_mode,
        window_size=window_size,
        swa_is_causal=swa_is_causal,
    )


def prepare_gemma4_blocks(
    layers,
    layer_types,
    num_q_heads_per_layer,
    kv_shapes,
    is_kv_eq_v_per_layer,
    producer_of,
    has_ple,
    window_size,
    swa_mode,
    swa_is_causal,
):
    """Install registered blocks and share compiled executors by structure."""
    compiled_by_spec = {}
    compiled_blocks = []
    for i, layer in enumerate(list(layers)):
        kind = "writer" if producer_of[i] is None else "shared"
        block = Gemma4Block(
            layer,
            kind,
            num_q_heads_per_layer[i],
            kv_shapes[i][0],
            kv_shapes[i][1],
            is_kv_eq_v_per_layer[i],
            has_ple,
        )
        layers[i] = block
        spec = _block_spec(
            block,
            layer_types[i],
            window_size,
            swa_mode,
            swa_is_causal,
        )
        if spec not in compiled_by_spec:
            compiled_by_spec[spec] = torch.compile(
                _make_block_forward(spec), dynamic=False, fullgraph=True
            )
        compiled_blocks.append(compiled_by_spec[spec])
    return compiled_blocks


def _build_layer_masks(
    model,
    attn_mask,
    seq_len,
    batch_size,
    block_base,
    sliding_key_cache_coords=None,
):
    """Build the text-only per-layer-type mask dict {full_attention, sliding_attention}.

    ``attn_mask`` is the base causal mask the caller built (column index = cache
    slot). Global ("full_attention") layers use it as-is (plain causal). Sliding
    ("sliding_attention") layers intersect it with a causal sliding-window band
    using each query row's cache coordinate ``block_base + j`` (see
    ``add_causal_sliding_window_band``).

    ``block_base`` is the cache column the first query row occupies — the first
    entry of the block's ``cache_index`` (``int(cache_index[0])``).

    This is the text-decoder mask policy. The unified VLM adapter
    (``hf_gemma4_mm``) needs a bidirectional vision overlay OR-ed into both mask
    types, so it builds its own mask dict and passes it to
    ``_run_blocks_over_embeds(..., masks=...)`` rather than calling this.
    """
    cfg = text_config(model.config)
    query_coords = (torch.arange(seq_len)[None, :] + block_base).expand(
        batch_size, seq_len
    )
    sliding_mask = add_causal_sliding_window_band(
        attn_mask,
        query_coords,
        cfg.sliding_window,
        key_cache_coords=sliding_key_cache_coords,
    )
    return {"full_attention": attn_mask, "sliding_attention": sliding_mask}


@optional_spyre_config_patch({"frontend_pool_allocation": True})
def _run_blocks_over_embeds(
    model,
    h,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
    masks=None,
    per_layer_inputs=None,
    query_row_mask=None,
):
    """Run the compiled Gemma 4 decoder blocks over precomputed embeddings.

    Shared by the text-only causal LM (``_run_backbone_forward``) and the VLM
    adapter (``hf_gemma4_mm``, which drives the decoder from image-scattered
    ``inputs_embeds``). Builds per-type RoPE freqs, then runs the blocks under a
    per-layer-type mask dict and applies the final norm.

    ``masks`` (optional ``{layer_type: mask}``) lets a caller supply its own
    per-type masks — the VLM passes masks with the bidirectional vision overlay
    OR-ed in. When ``None``, the text-only causal + sliding masks are built from
    ``attn_mask`` via ``_build_layer_masks`` (``attn_mask`` is ignored when
    ``masks`` is given).

    ``per_layer_inputs`` (optional ``[B, S, num_hidden_layers, ple_dim]``) is
    the combined PLE tensor from ``_compute_per_layer_inputs``, or ``None`` for
    non-PLE models (dense 12B/31B and the 12B VLM) — in which case
    ``per_layer_input=None`` is passed to each block, never read since
    ``has_ple=False`` gates the PLE tail off. A ``None`` (not a zero-length
    tensor) keeps the "no zero-length tensors on Spyre" rule on the shared path.

    ``query_row_mask`` is the optional ``[B, S, 1]`` validity multiplier for
    block-padded text prefill. Each compiled block applies it to its output
    because a finite all-masked attention row is not guaranteed to produce
    zero. Keeping this operation inside the compiled graph also preserves the
    expected layout at the boundary between blocks.

    Dense/E layers dispatch on ``model._spyre_producer_of[i]``: ``None`` runs
    the full block (writes its own KV cache, returns a 3-tuple); an int runs the
    shared block against that producer layer's cache (returns 1 tensor; the
    shared layer's own cache entry is never written). Dedicated MoE blocks keep
    their original seven-argument call contract.
    """
    swa_mode = getattr(model, "_spyre_swa_mode", None)
    backbone = _gemma4_backbone(model)
    cfg = text_config(model.config)

    # Per-layer-type RoPE freqs (sliding theta vs global proportional theta).
    freqs = {
        layer_type: rope(h, position_ids)
        for layer_type, rope in model._spyre_rope.items()
    }

    bsz, seq_len = h.shape[0], h.shape[1]
    # Read once per step, outside every compiled layer. The position is used only
    # to construct runtime tensor data and manage the compact eager cache.
    block_base = int(cache_index[0]) if masks is None or swa_mode else 0

    prefill_step = None
    if swa_mode == "anchored" and seq_len > 1:
        prompt_len = getattr(model, "_spyre_padded_prompt_len", block_base + seq_len)
        sliding_layer = cfg.layer_types.index("sliding_attention")
        capacity = physical_cache_capacity(key_caches[sliding_layer])
        if prompt_len > capacity:
            prefill_step = prefill_ring_step(
                block_base, seq_len, capacity, cache_index.device
            )

    if masks is None:
        masks = _build_layer_masks(
            model,
            attn_mask,
            seq_len,
            bsz,
            block_base,
            sliding_key_cache_coords=(
                prefill_step.key_cache_coords if prefill_step is not None else None
            ),
        )

    if seq_len > 1 and block_base == 0:
        # A new prefill invalidates state retained by an earlier generate call.
        model._spyre_swa_state = None
    state = getattr(model, "_spyre_swa_state", None)

    if swa_mode == "anchored" and state is None and seq_len == 1:
        # Compact only once all prefill chunks have populated the owning caches.
        prompt_len = getattr(model, "_spyre_padded_prompt_len", block_base)
        state = SlidingWindowCache.after_prefill(
            cfg.sliding_window, prompt_len, valid_start_for(model, bsz)
        )
        compact_sliding_buffers(
            cfg.layer_types,
            key_caches,
            value_caches,
            state,
            prompt_len,
            producer_of=model._spyre_producer_of,
        )
        model._spyre_swa_state = state

    if swa_mode and state is not None:
        step = anchored_step(state, cache_index.device, h.dtype)
        if step.do_shift:
            roll_sliding_buffers(
                cfg.layer_types,
                key_caches,
                value_caches,
                producer_of=model._spyre_producer_of,
            )
        masks["sliding_attention"] = step.attention_mask
        sliding_index = step.cache_index
    elif prefill_step is not None:
        sliding_index = prefill_step.cache_index
    else:
        sliding_index = cache_index

    backbone_layers = backbone.layers
    producer_of = model._spyre_producer_of
    is_moe = bool(getattr(cfg, "enable_moe_block", False))
    sliding_masks_by_capacity = {}
    for i, compiled_block in enumerate(model._spyre_compiled_blocks):
        lt = cfg.layer_types[i]
        is_sliding = lt == "sliding_attention"
        # Each PLE slice needs fresh offset-0 storage at the graph boundary. A
        # singleton decode slice reports contiguous despite retaining the
        # parent's nonzero storage offset, so contiguous() is not sufficient;
        # clone() is. Inductor otherwise drops the graph input's storage_offset
        # and later layers read layer 0's PLE values. This copies only the small
        # PLE slice, not any KV cache.
        pli = (
            _offset_zero_per_layer_input(per_layer_inputs, i)
            if per_layer_inputs is not None
            else None
        )
        p = producer_of[i]
        block = backbone_layers[i]
        selected_mask = masks[lt]
        if is_sliding and swa_mode:
            cache = key_caches[i] if p is None else key_caches[p]
            capacity = physical_cache_capacity(cache)
            if (
                swa_mode == "anchored"
                and state is not None
                and seq_len == 1
                and capacity != state.capacity
            ):
                raise RuntimeError(
                    f"anchored SWA layer {i} has cache capacity {capacity}, "
                    f"expected compact capacity {state.capacity}"
                )
            if capacity not in sliding_masks_by_capacity:
                sliding_masks_by_capacity[capacity] = fit_attention_mask(
                    selected_mask, capacity
                )
            selected_mask = sliding_masks_by_capacity[capacity]
            # A chunked-prefill cache can be a prefix view of the physical
            # allocation on its first invocation.  The compiled in-place cache
            # update subsequently exposes the owner, which is why the reusable
            # mask above is sized to ``capacity``.  Match the custom op's exact
            # Lk contract to the logical view presented by this invocation.
            logical_width = cache.size(2)
            if selected_mask.size(-1) != logical_width:
                selected_mask = selected_mask[..., :logical_width]
        if is_moe:
            # MoE retains its split compiled regions while sharing the custom
            # attention op and compact-cache driver.
            h, key_caches[i], value_caches[i] = compiled_block(
                h,
                freqs[lt],
                selected_mask,
                key_caches[i],
                value_caches[i],
                sliding_index if is_sliding else cache_index,
                backbone_layers[i].layer_scalar,
            )
        elif p is None:
            h, key_caches[i], value_caches[i] = compiled_block(
                _block_state(block),
                h,
                freqs[lt],
                selected_mask,
                key_caches[i],
                value_caches[i],
                sliding_index if is_sliding else cache_index,
                pli,
                query_row_mask,
            )
        else:
            # KV-sharing layer: read the producer's cache, write nothing.
            h, _, _ = compiled_block(
                _block_state(block),
                h,
                freqs[lt],
                selected_mask,
                key_caches[p],
                value_caches[p],
                None,
                pli,
                query_row_mask,
            )
    # Shared-layer list entries must follow any producer cache replacement.
    rebind_shared_caches(key_caches, value_caches, producer_of)

    if swa_mode == "anchored" and state is not None and seq_len == 1:
        state.advance()

    norm = backbone.norm
    weight = norm.weight if norm.with_scale else None
    h = _compiled_gemma4_rms_norm(h, weight, norm.eps)
    return h


def _run_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Gemma 4 backbone: scaled embedding, per-type RoPE + masks, blocks, norm.

    Text-only path: embed the ids (scaled word embedding), neutralize left-pad
    rows for dense/E models, compute the PLE tensor (``None`` for non-PLE
    models), then delegate to ``_run_blocks_over_embeds`` (no blockwise vision
    band).
    """
    h = embed_text_tokens(model, input_ids)
    # Only prefill can contain fully-masked left-pad query rows. Avoid the CPU
    # mask transfer and reduction on every single-token decode step.
    query_row_mask = None
    cfg = text_config(model.config)
    if h.shape[1] > 1 and not getattr(cfg, "enable_moe_block", False):
        query_row_mask = _query_row_mask(h, attn_mask)
        h = h * query_row_mask
    per_layer_inputs = _compute_per_layer_inputs(model, h, input_ids)
    return _run_blocks_over_embeds(
        model,
        h,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
        per_layer_inputs=per_layer_inputs,
        query_row_mask=query_row_mask,
    )


def _run_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Gemma 4 causal-LM forward: backbone + LM head + logit softcap."""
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


def _setup_gemma4_text_decoder(model, *, allow_moe=False):
    """Shared attention-side Spyre prep for the Gemma 4 text decoder (in-place).

    Factored out of ``prepare_text_decoder_for_spyre`` so the MoE adapter
    (``hf_gemma4_moe``) can reuse the identical RMSNorm patch, per-type RoPE,
    per-layer KV-cache shapes, and LM-head padding without duplicating them or
    inheriting the dense path's MoE assert / dense-block compile. This helper
    does everything EXCEPT build ``model._spyre_compiled_blocks`` — the caller
    owns that (dense vs. MoE blocks differ).

    Steps:
      1. Record the supported E-variant PLE/KV-sharing features. The MoE gate is
         caller-controlled via ``allow_moe`` (the dense path forbids MoE; the
         MoE path requires it and asserts that separately).
      2. Patch ``Gemma4RMSNorm`` for the fp16 Spyre path.
      3. Build one ``PrecomputedRotaryEmbedding`` per layer type.
      4. Record per-layer KV-cache shapes (sliding vs global differ).
      5. Prepare the padded LM head and a TP vocabulary gather when needed.

    Returns ``(num_q_heads_per_layer, kv_shapes, is_kv_eq_v_per_layer)`` — the
    per-layer geometry the caller needs to compile its blocks.
    """
    backbone = _gemma4_backbone(model)
    cfg = text_config(model.config)

    # E-variant features (handled): PLE flag + KV-share producer map.
    model._spyre_has_ple = bool(getattr(cfg, "hidden_size_per_layer_input", 0))
    model._spyre_producer_of = _shared_producer_map(cfg)

    if allow_moe:
        assert (
            not model._spyre_has_ple
        ), "Gemma 4 MoE adapter does not support per-layer embeddings (PLE)."
        assert not getattr(
            cfg, "num_kv_shared_layers", 0
        ), "Gemma 4 MoE adapter does not support KV-sharing across layers."
    else:
        assert not getattr(cfg, "enable_moe_block", False), (
            "Gemma 4 dense adapter does not support MoE blocks "
            "(enable_moe_block=True); use hf_gemma4_moe."
        )

    # Patch whichever concrete RMSNorm class this model uses. The norm module
    # closest to a decoder layer's input_layernorm is representative.
    rmsnorm_cls = type(backbone.layers[0].input_layernorm)
    _patch_gemma4_rmsnorm(rmsnorm_cls)

    attention_k_eq_v = getattr(cfg, "attention_k_eq_v", False)
    layer_configs = cfg.per_layer_config
    num_q_heads_per_layer = []
    kv_shapes = []
    is_kv_eq_v_per_layer = []
    for i, (layer_type, layer_cfg) in enumerate(zip(cfg.layer_types, layer_configs)):
        head_dim = layer_cfg.head_dim
        assert head_dim % 2 == 0 and head_dim // 2 >= 64, (
            f"Gemma 4 layer {i} head_dim={head_dim}: head_dim/2 must be >= 64 "
            "(one Spyre stick). A padded variant is not implemented for this adapter."
        )
        # HF updates the Linear metadata when its colwise TP plan shards Q/K/V.
        # Derive local head counts from those modules rather than retaining the
        # global config counts; otherwise a 2-way shard producing 2048 Q values
        # is incorrectly viewed as 16 * 256 (=4096) values.
        attn = backbone.layers[i].self_attn
        num_q_heads = _projection_head_count(
            attn.q_proj, cfg.num_attention_heads, head_dim
        )
        k_proj = getattr(attn, "k_proj", None)
        if k_proj is None:
            # KV-sharing layers intentionally omit K/V projections. Reuse the
            # already-derived local KV geometry of their producer.
            producer = model._spyre_producer_of[i]
            assert producer is not None
            num_kv_heads = kv_shapes[producer][0]
        else:
            num_kv_heads = _projection_head_count(
                k_proj, layer_cfg.num_key_value_heads, head_dim
            )
        num_q_heads_per_layer.append(num_q_heads)
        kv_shapes.append((num_kv_heads, head_dim, head_dim))
        is_kv_eq_v_per_layer.append(attention_k_eq_v and layer_type == "full_attention")
    model._spyre_kv_shapes = kv_shapes

    # One PrecomputedRotaryEmbedding per layer type, reading the model's
    # per-type inv_freq + attention_scaling buffers via a shim. No padding:
    # the global proportional RoPE already encodes its NoPE tail as zero freqs.
    rope = backbone.rotary_emb
    model._spyre_rope = {}
    for layer_type in set(cfg.layer_types):
        inv_freq = getattr(rope, f"{layer_type}_inv_freq")
        scaling = getattr(rope, f"{layer_type}_attention_scaling")
        model._spyre_rope[layer_type] = PrecomputedRotaryEmbedding(
            InvFreqShim(inv_freq, scaling)
        )

    cap = cfg.final_logit_softcapping

    def process_logits(logits):
        if cap is not None:
            logits = logits / cap
            logits = torch.tanh(logits)
            logits = logits * cap
        return logits

    prepare_lm_head_for_spyre(model, logits_processor=process_logits)

    return num_q_heads_per_layer, kv_shapes, is_kv_eq_v_per_layer


def prepare_text_decoder_for_spyre(model):
    """Prepare ONLY the Gemma 4 **dense** text decoder for Spyre (in-place).

    Runs the shared attention-side setup (``_setup_gemma4_text_decoder``:
    feature dispatch, RMSNorm patch, per-type RoPE, KV shapes, LM-head padding)
    then installs registered dense blocks and compiles one parameter-explicit
    executor per structural layer class. The MoE adapter (``hf_gemma4_moe``)
    calls the same seam with ``allow_moe=True`` and compiles its own MoE blocks.
    """
    backbone = _gemma4_backbone(model)
    cfg = text_config(model.config)
    num_q_heads_per_layer, kv_shapes, is_kv_eq_v_per_layer = _setup_gemma4_text_decoder(
        model, allow_moe=False
    )

    if not hasattr(model, "_spyre_swa_mode"):
        model._spyre_swa_mode = "anchored"
    if not hasattr(model, "_spyre_swa_is_causal"):
        model._spyre_swa_is_causal = True
    if model._spyre_swa_mode == "anchored":
        model._spyre_cache_allocator = allocate_swa_caches

    model._spyre_compiled_blocks = prepare_gemma4_blocks(
        backbone.layers,
        cfg.layer_types,
        num_q_heads_per_layer,
        kv_shapes,
        is_kv_eq_v_per_layer,
        model._spyre_producer_of,
        model._spyre_has_ple,
        cfg.sliding_window,
        model._spyre_swa_mode,
        model._spyre_swa_is_causal,
    )


def prepare_for_spyre(model):
    """Apply Spyre adaptations to a Gemma 4 causal-LM model in-place.

    Handles both the dense 12B/31B variants and the E2B/E4B E-variants
    (per-layer embeddings + KV-sharing); see ``prepare_text_decoder_for_spyre``.
    """
    prepare_text_decoder_for_spyre(model)
