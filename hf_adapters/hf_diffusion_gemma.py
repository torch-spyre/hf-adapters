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

# CPU Offloading:
# - diffusion_gemma.denoising_sampler
# - diffusion_gemma.moe_layer_tail
# - torch.nonzero
# - torch.softmax
# - rope.rotation_lookup
# End CPU Offloading

"""
HuggingFace Transformers adapter for ``google/diffusiongemma-26B-A4B-it`` on Spyre.

DiffusionGemma is a block-diffusion LLM — **not** an autoregressive causal LM.
Key differences from every other adapter in this repo:

Architecture
~~~~~~~~~~~~
- **Encoder-decoder split.** A causal *encoder* processes all previous tokens and
  builds a KV cache (same as a standard AR decoder).  A fully *bidirectional
  decoder* re-runs a fixed-width "canvas" of ``config.canvas_length`` (256) tokens
  at every denoising step, attending to the encoder's frozen KV cache.  The decoder
  has no KV cache of its own; every denoising step is a full ``[B, 256, H]``
  bidirectional forward.
- **MoE at every layer.** Both the encoder and decoder have a dense MLP (SwiGLU,
  ``intermediate_size=2112``) and a sparse MoE (128 experts, top-8,
  ``moe_intermediate_size=704``) whose outputs are summed.  The MoE router and
  experts use ``nonzero()`` + a Python loop over alive experts and are not
  compilable on Spyre — they run on CPU via the stock HF eager dispatch after
  each compiled attention+dense-MLP block, matching the pattern other adapters
  use for non-compilable ops.
- **Alternating sliding / global attention** (identical to Gemma 4):
  ``sliding_attention`` layers use ``head_dim=256``, ``full_attention`` layers use
  ``head_dim=512`` with ``k_eq_v`` (no ``v_proj``), and per-head Q/K/V RMSNorm.
  Unscaled SDPA (``scale=1.0``).
- **Sandwich norms + ``layer_scalar``** (same as Gemma 4 dense).
- **Self-conditioning.** At each denoising step, the previous step's logits
  ``[B, 256, vocab]`` are embedded via a ``self_conditioning_emb`` linear and added
  to the canvas embedding before the decoder layers.

Generation loop
~~~~~~~~~~~~~~~
DiffusionGemma's ``generate`` is a *block-diffusion loop*, not AR token-by-token:

1. Encode all previously generated tokens → KV cache (causal).
2. Randomly initialize a canvas of 256 tokens.
3. For ``max_denoising_steps`` (default 48) denoising steps:
   a. Run the bidirectional decoder over the canvas + encoder KV cache.
   b. Apply temperature schedule + entropy-bound acceptance/renoising.
   c. Early-exit if the stable-and-confident stopping criterion fires.
4. Append the accepted canvas to ``input_ids``; go to step 1.

The Spyre adapter implements a custom generate loop (acceptance / renoising /
stopping on CPU) and routes all **compiled forward passes** (encoder and decoder)
through Spyre blocks instead of stock HF layers.

Spyre adaptations
~~~~~~~~~~~~~~~~~
- ``_patch_diffusion_gemma_rmsnorm``: the Gemma4-style RMSNorm (``self.variance_epsilon``,
  optionally scale-free) patched to stay fp16 on Spyre (same as ``hf_gemma4``).
- Encoder blocks: compiled ``_DiffGemmaBlock`` (attention + dense MLP + KV cache write).
  Sliding layers: causal + sliding-window attention, separate V.
  Full-attention layers: causal, ``k_eq_v``, ``head_dim=512``.
- Decoder blocks: compiled ``_DiffGemmaBlock`` (attention + dense MLP, bidirectional, no KV write).
- MoE: runs on CPU after each compiled block via the stock HF ``DiffusionGemmaTextExperts``
  eager dispatch (``nonzero()`` + Python loop).  Not compiled — matches the pattern
  other adapters use for non-compilable ops.
- LM head: smooth-padded (``pad_lm_head``), runs on Spyre.
- Self-conditioning: soft embeddings computed via ``embed_tokens`` on Spyre,
  combined via ``dec.self_conditioning`` on Spyre before the decoder layers.

Tensor parallelism
~~~~~~~~~~~~~~~~~~
TP sharding uses **manual weight slicing + in-graph all-reduce**, not HF's
``DistributedConfig`` / DTensor.  The DTensor RowwiseParallel path calls
``dist.all_reduce`` eagerly in module.forward — on Spyre there is no ``gloo``
backend for Spyre tensors, so that call hangs indefinitely.

Instead, ``_apply_tp_sharding`` slices colwise projections along dim-0 and rowwise
projections along dim-1 by ``rank``/``world_size`` (matching standard Megatron-LM
column/row parallel linear).  The compiled attention and MLP blocks then call
``torch.distributed.all_reduce`` on the ``o_proj`` and ``down_proj`` outputs
respectively **before** returning.  ``torch.compile`` sees ``c10d_functional.all_reduce``
(the functional form used inside compiled graphs) and the Spyre inductor lowers it
to ``spyre.all_reduce_async`` — an on-chip all-reduce, no PCIe round-trip.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer, AutoProcessor

    model = AutoSpyreModelForCausalLM.from_pretrained(
        "google/diffusiongemma-26B-A4B-it"
    )
    processor = AutoProcessor.from_pretrained("google/diffusiongemma-26B-A4B-it")
    chat = [{"role": "user", "content": "Why is the sky blue?"}]
    input_ids = processor.apply_chat_template(
        chat, tokenize=True, return_tensors="pt"
    )
    output = model.generate(input_ids, max_new_tokens=256)
"""

import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from hf_adapters.hf_common import (
    DEVICE,
    InvFreqShim,
    PrecomputedRotaryEmbedding,
    add_causal_sliding_window_band,
    apply_rope_matmul,
    kv_cache_update,
    pad_lm_head,
    text_config,
)

# ---------------------------------------------------------------------------
# RMSNorm patch (Gemma4-style: ``self.variance_epsilon``, optionally scale-free)
# ---------------------------------------------------------------------------


def _patch_diffusion_gemma_rmsnorm(rmsnorm_cls: type[nn.Module]) -> None:
    """Patch ``DiffusionGemmaRMSNorm.forward`` to avoid the keepdim [B,S,1] intermediate on Spyre.

    The stock ``forward`` upcasts to fp32, calls ``_norm`` (which produces a
    ``[B, S, 1]`` keepdim tensor), then downcasts.  On Spyre the keepdim tensor
    has a mis-matched eager layout that triggers RetileWarning when it crosses
    into a compiled graph.

    Replacement: use ``F.rms_norm`` (torch >= 2.4) which fuses the reduction
    inside a single op and never exposes a ``[B, S, 1]`` intermediate to eager.
    Falls back to the manual keepdim path on CPU (no retile risk there).
    """

    def _forward_patched(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.device.type == "spyre":
            # F.rms_norm fuses mean+rsqrt; no [B,S,1] keepdim tensor escapes eager.
            normed = torch.nn.functional.rms_norm(
                hidden_states,
                (hidden_states.shape[-1],),
                weight=None,
                eps=self.variance_epsilon,
            )
            if self.with_scale:
                normed = normed * self.weight
            return normed
        # CPU path: match stock HF fp32 upcasting exactly.
        xf = hidden_states.float()
        rms = (xf * xf).mean(-1, keepdim=True).add_(self.variance_epsilon).rsqrt_()
        xf = xf * rms
        if self.with_scale:
            xf = xf * self.weight.float()
        return xf.type_as(hidden_states)

    rmsnorm_cls.forward = _forward_patched


# ---------------------------------------------------------------------------
# Attention blocks
# ---------------------------------------------------------------------------


class _DiffGemmaAttn(nn.Module):
    """Shared attention core used by both encoder and decoder compiled blocks.

    Identical to Gemma4Attention (see ``hf_gemma4``) but:
    - works for both encoder (KV-cache write) and decoder (read-only from
      encoder cache, no write) via the ``encoder_mode`` flag.
    - ``is_kv_eq_v`` mirrors the Gemma 4 global-layer pattern.

    Under tensor parallelism weights are sliced by ``_apply_tp_sharding`` and
    a ``torch.distributed.all_reduce`` on the ``o_proj`` output is fused inside
    the compiled graph as ``spyre.all_reduce_async``.
    """

    def __init__(self, attn, head_dim, is_kv_eq_v, encoder_mode: bool, tp_group=None):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj  # None when is_kv_eq_v
        self.o_proj = attn.o_proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.v_norm = attn.v_norm
        self.head_dim = head_dim
        self.is_kv_eq_v = is_kv_eq_v
        self.encoder_mode = encoder_mode
        # DiffusionGemma uses scale=1.0 (same as Gemma 4)
        self.scaling = attn.scaling
        # Non-None only under TP; the all-reduce is inside the compiled graph so
        # torch.compile lowers it to spyre.all_reduce_async (on-chip collective).
        self.tp_group = tp_group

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

        # Derive head counts from the actual (post-TP-sharding) weight shapes so
        # the view is correct whether or not the weights have been sliced.
        num_q_heads = self.q_proj.weight.shape[0] // self.head_dim
        num_kv_heads = self.k_proj.weight.shape[0] // self.head_dim

        q = self.q_proj(hidden_states).view(bsz, seq_len, num_q_heads, self.head_dim)
        k_lin = self.k_proj(hidden_states).view(
            bsz, seq_len, num_kv_heads, self.head_dim
        )

        if self.is_kv_eq_v:
            # Global layers: V reuses k_proj output (pre-k_norm, pre-RoPE) through v_norm.
            v = self.v_norm(k_lin).transpose(1, 2)
        else:
            v = self.v_proj(hidden_states).view(
                bsz, seq_len, num_kv_heads, self.head_dim
            )
            v = self.v_norm(v).transpose(1, 2)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k_lin).transpose(1, 2)
        q = apply_rope_matmul(q, selected_freqs)
        k = apply_rope_matmul(k, selected_freqs)

        if self.encoder_mode:
            # Encoder writes the KV cache (standard AR-style).
            key_cache, value_cache = kv_cache_update(
                k, v, key_cache, value_cache, cache_index
            )
            attn_k, attn_v = key_cache, value_cache
        else:
            # Decoder: write the current canvas K/V into the slots immediately
            # after the encoder prefix so SDPA sees [encoder KV | canvas KV].
            # cache_index points at positions [cache_len, cache_len + canvas_len).
            # kv_cache_update is in-place, so the same cache tensor gets the
            # canvas tokens written fresh at each denoising step before SDPA.
            attn_k, attn_v = kv_cache_update(k, v, key_cache, value_cache, cache_index)

        attn_out = F.scaled_dot_product_attention(
            q,
            attn_k,
            attn_v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=self.scaling,
            enable_gqa=True,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        out = self.o_proj(attn_out)
        if self.tp_group is not None:
            # All-reduce inside the compiled graph; torch.compile lowers this to
            # spyre.all_reduce_async (on-chip collective).
            # Spyre hardware only supports fp16 for the 'add' (sum) collective;
            # bf16 (dtype code 15) raises "Unsupported operation 'add' for
            # data type BFLOAT16" at allreduce_plan time.  Cast to fp16 for the
            # all-reduce and cast back to preserve the model's working dtype.
            import torch.distributed as dist

            orig_dtype = out.dtype
            if orig_dtype == torch.bfloat16:
                out = out.to(torch.float16)
            dist.all_reduce(out, group=self.tp_group)
            if orig_dtype == torch.bfloat16:
                out = out.to(orig_dtype)
        return out, key_cache, value_cache


class _DiffGemmaBlockAttn(nn.Module):
    """Compiled first half of a DiffusionGemma layer: layernorm + attention only.

    Returns ``(attn_out, residual, key_cache, value_cache)``.  Under TP the
    all-reduce on ``o_proj`` output is fused inside the compiled graph as
    ``spyre.all_reduce_async`` (on-chip collective, no PCIe round-trip).
    """

    def __init__(self, layer, head_dim, is_kv_eq_v, encoder_mode: bool, tp_group=None):
        super().__init__()
        self.self_attn = _DiffGemmaAttn(
            layer.self_attn, head_dim, is_kv_eq_v, encoder_mode, tp_group=tp_group
        )
        self.input_layernorm = layer.input_layernorm
        self.train(layer.training)

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        attn_out, key_cache, value_cache = self.self_attn(
            h, selected_freqs, attn_mask, key_cache, value_cache, cache_index
        )
        return attn_out, residual, key_cache, value_cache


class _DiffGemmaBlockMLP(nn.Module):
    """Compiled second half of a DiffusionGemma layer: post-attn norm + dense MLP.

    Takes ``h`` (= residual + post_attention_layernorm(attn_out)) and returns
    ``(mlp_out, residual)``.  Under TP the all-reduce on ``down_proj`` output is
    fused inside the compiled graph as ``spyre.all_reduce_async`` (on-chip).
    """

    def __init__(self, layer, tp_group=None):
        super().__init__()
        self.mlp = layer.mlp
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.pre_feedforward_layernorm = layer.pre_feedforward_layernorm
        self.post_feedforward_layernorm_1 = layer.post_feedforward_layernorm_1
        self.tp_group = tp_group
        self.train(layer.training)

    def forward(self, h, residual_attn):
        # Sandwich norm on attn output, add residual → new residual for MLP.
        h = residual_attn + self.post_attention_layernorm(h)
        residual_mlp = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        if self.tp_group is not None:
            # All-reduce for TP rowwise down_proj; fused to spyre.all_reduce_async
            # inside the compiled graph (torch.compile sees c10d_functional form).
            # Cast to fp16 for the collective — bf16 is not supported by Spyre
            # hardware's 'add' (sum) reduction (allreduce_plan rejects dtype 15).
            import torch.distributed as dist

            orig_dtype = h.dtype
            if orig_dtype == torch.bfloat16:
                h = h.to(torch.float16)
            dist.all_reduce(h, group=self.tp_group)
            if orig_dtype == torch.bfloat16:
                h = h.to(orig_dtype)
        return h, residual_mlp  # (mlp_out, residual_before_moe)


def _compile_block(layer, head_dim, is_kv_eq_v, encoder_mode, tp_group=None):
    attn_block = _DiffGemmaBlockAttn(
        layer, head_dim, is_kv_eq_v, encoder_mode, tp_group=tp_group
    )
    mlp_block = _DiffGemmaBlockMLP(layer, tp_group=tp_group)
    return (
        torch.compile(attn_block, dynamic=False),
        torch.compile(mlp_block, dynamic=False),
    )


# ---------------------------------------------------------------------------
# KV-cache shapes
# ---------------------------------------------------------------------------


def _kv_shapes_for_model(model, cfg):
    """Per-layer ``(num_kv_heads, head_dim, v_head_dim)`` for the encoder/decoder.

    ``head_dim`` and ``num_key_value_heads`` are per-layer attributes on
    ``DiffusionGemmaTextConfig`` — accessing them globally raises
    ``AmbiguousGlobalPerLayerAttributeError``. Always read from
    ``per_layer_config[i]``.

    Under tensor parallelism ``k_proj.weight`` is sliced along dim-0 by
    ``_apply_tp_sharding``, so the effective ``num_kv_heads`` per device is
    ``config_kv_heads / tp_size``.  We derive it from the actual weight shape so
    both TP and non-TP paths are handled automatically.
    """
    enc_text = model.model.encoder.language_model
    num_layers = cfg.num_hidden_layers
    shapes = []
    for i in range(num_layers):
        layer_cfg = cfg.per_layer_config[i]
        head_dim = layer_cfg.head_dim
        kv_heads = enc_text.layers[i].self_attn.k_proj.weight.shape[0] // head_dim
        shapes.append((kv_heads, head_dim, head_dim))
    return shapes


# ---------------------------------------------------------------------------
# Forward helpers: build masks and run compiled blocks
# ---------------------------------------------------------------------------


def _build_encoder_masks(model, attn_mask, seq_len, batch_size, block_base, cfg):
    """Per-layer-type causal (+ optional sliding) masks for the encoder."""
    query_coords = (torch.arange(seq_len)[None, :] + block_base).expand(
        batch_size, seq_len
    )
    sliding_mask = add_causal_sliding_window_band(
        attn_mask, query_coords, cfg.sliding_window
    )
    return {"full_attention": attn_mask, "sliding_attention": sliding_mask}


def _build_decoder_mask(
    seq_len, batch_size, encoder_cache_len, prompt_offsets, dtype, max_cache_len
):
    """Bidirectional decoder mask: canvas attends to all encoder keys + itself.

    Shape: ``[B, 1, canvas_len, max_cache_len]``.
    The mask spans the full KV cache width so it broadcasts against the
    pre-allocated ``key_cache`` tensor (shape ``[B, n_kv, max_cache_len, hd]``).
    Positions beyond ``encoder_cache_len + canvas_len`` are masked out (cache tail).
    The canvas positions are fully bidirectional (no causal restriction).
    Encoder positions masked for left-padding only.
    """
    from hf_adapters.hf_common import _mask_fill_value

    fill = _mask_fill_value(dtype)
    active_kv = encoder_cache_len + seq_len
    mask = torch.full((batch_size, 1, seq_len, max_cache_len), fill, dtype=dtype)
    # Unmask the active region (left-pad of encoder + canvas)
    mask[:, :, :, :active_kv] = 0
    # Re-mask left-pad of the encoder portion
    if isinstance(prompt_offsets, torch.Tensor):
        for b in range(batch_size):
            mask[b, :, :, : int(prompt_offsets[b].item())] = fill
    elif prompt_offsets > 0:
        mask[:, :, :, :prompt_offsets] = fill
    return mask


def _finish_layer(layer, dense_1, residual, layer_scalar):
    """Combine dense MLP + MoE outputs and apply the layer residual + scalar.

    ``dense_1``  — post_feedforward_layernorm_1(down_proj output), already reduced & normed
    ``residual`` — hidden_states before MLP (after attn residual add)

    Mirrors the tail of ``DiffusionGemmaEncoderTextLayer.forward``:
        flat      = residual.reshape(-1, H)
        expert_in = pre_feedforward_layernorm_2(flat)
        _, w, idx = router(flat)
        moe_out   = experts(expert_in, idx, w).reshape(residual.shape)
        moe_2     = post_feedforward_layernorm_2(moe_out)
        combined  = post_feedforward_layernorm(dense_1 + moe_2)
        h         = (residual + combined) * layer_scalar
    """
    dev = residual.device
    r_cpu = residual.to("cpu")
    d_cpu = dense_1.to("cpu")

    flat = r_cpu.reshape(-1, r_cpu.shape[-1])
    expert_in = layer.pre_feedforward_layernorm_2(flat)
    _, top_k_weights, top_k_index = layer.router(flat)
    moe_out = layer.experts(expert_in, top_k_index, top_k_weights)
    moe_out = moe_out.reshape(r_cpu.shape)
    moe_2 = layer.post_feedforward_layernorm_2(moe_out)

    combined = layer.post_feedforward_layernorm(d_cpu + moe_2)
    h_cpu = (r_cpu + combined) * layer_scalar
    # .contiguous() is required: a plain .to(dev) on a CPU tensor produces
    # row-major layout; the compiled block's next input expects stickified
    # layout — mismatch triggers RetileWarning and corrupts activations.
    return h_cpu.to(dev).contiguous()


def _run_layer(
    compiled_attn,
    compiled_mlp,
    layer,
    h,
    freq,
    mask,
    key_cache,
    value_cache,
    cache_index,
    layer_scalar,
):
    """Run one encoder/decoder layer: attn half → mlp half → MoE on CPU.

    Under TP, ``o_proj`` and ``down_proj`` outputs are all-reduced inside the
    compiled graph via ``torch.distributed.all_reduce``.  ``torch.compile``
    lowers this to ``spyre.all_reduce_async`` (on-chip collective, no PCIe
    round-trip).  MoE always runs on CPU after the compiled blocks.
    """
    # --- Attention half (compiled on Spyre, all-reduces fused inside) ---
    attn_out, residual_0, key_cache, value_cache = compiled_attn(
        h, freq, mask, key_cache, value_cache, cache_index
    )

    # --- MLP half (compiled on Spyre, all-reduces fused inside) ---
    mlp_out, residual_1 = compiled_mlp(attn_out, residual_0)
    dense_1 = layer.post_feedforward_layernorm_1(mlp_out.to(h.device))

    # --- MoE on CPU + layer residual ---
    h = _finish_layer(layer, dense_1, residual_1, layer_scalar)
    return h, key_cache, value_cache


def _run_encoder_blocks(
    model,
    h,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Run compiled encoder blocks (attention + dense MLP on Spyre, MoE on CPU)."""
    cfg = text_config(model.config)
    # encoder layers/norm live under model.model.encoder.language_model
    enc_text = model.model.encoder.language_model

    freqs = {
        lt: model._spyre_enc_rope[lt](h, position_ids) for lt in model._spyre_enc_rope
    }

    bsz, seq_len = h.shape[0], h.shape[1]
    block_base = int(cache_index[0])
    masks = _build_encoder_masks(model, attn_mask, seq_len, bsz, block_base, cfg)

    for i, (compiled_attn, compiled_mlp) in enumerate(model._spyre_enc_compiled_blocks):
        lt = cfg.layer_types[i]
        ls = float(enc_text.layers[i].layer_scalar)
        h, key_caches[i], value_caches[i] = _run_layer(
            compiled_attn,
            compiled_mlp,
            enc_text.layers[i],
            h,
            freqs[lt],
            masks[lt],
            key_caches[i],
            value_caches[i],
            cache_index,
            ls,
        )

    enc_text.norm(h)  # final encoder norm — result discarded, KV caches are the output
    return h


def _make_soft_embeddings(model, logits_cpu, dtype):
    """Convert raw CPU logits to soft embeddings.

    Mirrors ``DiffusionGemmaDecoder.forward``:
        soft = softmax(logits) @ embed_weight * embed_scale

    embed_tokens lives on Spyre, so we move the soft probs to Spyre, run the
    matmul there (same device as embed_tokens.weight), then keep the result on
    Spyre.  It enters the compiled decoder graph as a plain [B, 256, H] Spyre
    tensor without any prior eager-op layout annotation.
    """
    dec = model.model.decoder
    embed_w = dec.embed_tokens.weight  # on Spyre after move_model_to_spyre
    embed_scale = float(dec.embed_tokens.embed_scale)
    probs = logits_cpu.softmax(dim=-1, dtype=torch.float32).to(dtype).to(embed_w.device)
    soft = torch.matmul(probs, embed_w) * embed_scale
    return soft.contiguous()


def _run_decoder_blocks(
    model,
    canvas_embeds,
    position_ids,
    decoder_attn_mask,
    key_caches,
    value_caches,
    decoder_cache_index,  # [canvas_len] pointing at [cache_len, cache_len+canvas_len)
    soft_conditioning,  # [B, 256, H] on device, or None
):
    """Run compiled decoder blocks (attention + dense MLP on Spyre, MoE on CPU)."""
    cfg = text_config(model.config)
    # decoder layers/norm live directly on model.model.decoder
    dec = model.model.decoder

    h = canvas_embeds
    if soft_conditioning is None:
        soft_conditioning = torch.zeros_like(h)
    h = dec.self_conditioning(h, soft_conditioning)

    freqs = {
        lt: model._spyre_dec_rope[lt](h, position_ids) for lt in model._spyre_dec_rope
    }

    for i, (compiled_attn, compiled_mlp) in enumerate(model._spyre_dec_compiled_blocks):
        lt = cfg.layer_types[i]
        ls = float(dec.layers[i].layer_scalar)
        # Decoder mask per-layer-type (full_attention uses plain bidirectional,
        # sliding_attention intersects with the sliding window).
        mask = (
            decoder_attn_mask[lt]
            if isinstance(decoder_attn_mask, dict)
            else decoder_attn_mask
        )
        h, _, _ = _run_layer(
            compiled_attn,
            compiled_mlp,
            dec.layers[i],
            h,
            freqs[lt],
            mask,
            key_caches[i],
            value_caches[i],
            decoder_cache_index,
            ls,
        )

    return h


# ---------------------------------------------------------------------------
# Encoder forward (called by the diffusion generate loop)
# ---------------------------------------------------------------------------


def _run_encoder_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Encode ``input_ids`` into the KV cache and return hidden states."""
    # embed_tokens (DiffusionGemmaTextScaledWordEmbedding) lives on Spyre —
    # same 262K×2816 table as Gemma 4, which also runs on Spyre without issue.
    embed = model.model.encoder.language_model.embed_tokens
    h = embed(input_ids.to(embed.weight.device)).contiguous()
    return _run_encoder_blocks(
        model, h, position_ids, attn_mask, key_caches, value_caches, cache_index
    )


# ---------------------------------------------------------------------------
# Decoder forward (called at every denoising step)
# ---------------------------------------------------------------------------


def _run_decoder_forward(
    model,
    canvas_ids,
    position_ids,
    decoder_attn_mask,
    key_caches,
    value_caches,
    decoder_cache_index,  # [canvas_len] pointing at [cache_len, cache_len+canvas_len)
    soft_conditioning,  # [B, 256, H] on device, or None
):
    """Run the bidirectional decoder over a canvas, return logits."""
    embed = model.model.decoder.embed_tokens
    canvas_embeds = embed(canvas_ids.to(embed.weight.device)).contiguous()

    h = _run_decoder_blocks(
        model,
        canvas_embeds,
        position_ids,
        decoder_attn_mask,
        key_caches,
        value_caches,
        decoder_cache_index,
        soft_conditioning,
    )

    return model._spyre_dec_head(h)


# ---------------------------------------------------------------------------
# generate — Spyre-compatible block-diffusion loop
# ---------------------------------------------------------------------------


def generate(
    model,
    input_ids,
    attention_mask=None,
    max_new_tokens=256,
    max_denoising_steps=48,
    **kwargs,
):
    """Spyre block-diffusion generate loop for DiffusionGemma.

    Uses the standard HF generate API: accepts tokenized ``input_ids`` and
    ``attention_mask`` and returns a ``[B, prompt_len + new_tokens]`` integer
    tensor of output ids (prompt + generated), matching the shape contract of
    ``model.generate()`` for all other adapters.

    Outer loop: AR canvas generation (encode + N denoising steps per canvas).
    Inner loop: ``max_denoising_steps`` denoising passes per canvas.

    Sampling uses the HF ``EntropyBoundSampler`` and
    ``StableAndConfidentStoppingCriteria`` directly — identical behaviour to
    stock HF inference, no hand-rolled approximation.

    Args:
        model: prepared DiffusionGemma model on Spyre.
        input_ids: ``[B, L]`` token ids on CPU (left-padded by the tokenizer).
        attention_mask: ``[B, L]`` mask on CPU (1 for real tokens, 0 for pad).
            If ``None``, all tokens are treated as real.
        max_new_tokens: total number of new tokens to generate.
        max_denoising_steps: denoising steps per canvas (default 48).
        entropy_bound: entropy bound for the EB sampler (default 0.1).
        stability_threshold: stability steps for stopping (default 1).
        confidence_threshold: confidence threshold for stopping (default 0.005).

    Returns:
        ``torch.LongTensor`` of shape ``[B, generated_tokens]``: only the
        generated token ids (prompt is stripped from the output).
    """
    from transformers import StableAndConfidentStoppingCriteria
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        EntropyBoundSampler,
        EntropyBoundSamplerConfig,
    )

    from hf_adapters.hf_common import (
        allocate_kv_caches,
        build_prefill_mask,
        generation_cache_len,
        make_cache_index,
        normalize_generation_inputs,
    )

    entropy_bound = kwargs.pop("entropy_bound", 0.1)
    stability_threshold = kwargs.pop("stability_threshold", 1)
    confidence_threshold = kwargs.pop("confidence_threshold", 0.005)
    t_min = kwargs.pop("t_min", 0.4)
    t_max = kwargs.pop("t_max", 0.8)

    canvas_length = model.config.canvas_length  # 256
    vocab_size = text_config(model.config).vocab_size
    dtype = next(model.parameters()).dtype

    _norm = normalize_generation_inputs(input_ids, attention_mask)
    input_ids = _norm.input_ids
    padded_len = _norm.padded_len
    prompt_offsets = _norm.prompt_offsets
    position_ids_prompt = _norm.position_ids
    batch_size = input_ids.shape[0]

    # KV caches
    max_canvases = math.ceil(max_new_tokens / canvas_length)
    max_cache_len = generation_cache_len(padded_len, max_new_tokens + canvas_length)
    key_caches, value_caches = allocate_kv_caches(
        model, batch_size, max_cache_len, dtype
    )

    # HF sampler + stopping criteria (CPU, pure Python — identical to stock HF)
    sampler = EntropyBoundSampler(
        config=EntropyBoundSamplerConfig(entropy_bound=entropy_bound),
        canvas_length=canvas_length,
        vocab_size=vocab_size,
        max_denoising_steps=max_denoising_steps,
    )
    stopping_criteria = StableAndConfidentStoppingCriteria(
        stability_threshold=stability_threshold,
        confidence_threshold=confidence_threshold,
    )

    eos_ids = getattr(model.config, "eos_token_id", None)
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    finished = [False] * batch_size
    generated_ids = input_ids.tolist()

    # --- Encode prompt ---
    attn_mask = build_prefill_mask(
        batch_size, padded_len, max_cache_len, prompt_offsets, dtype=dtype
    ).to(DEVICE)
    _run_encoder_forward(
        model,
        input_ids.to(DEVICE),
        position_ids_prompt.to(DEVICE),
        attn_mask,
        key_caches,
        value_caches,
        make_cache_index(0, padded_len, device=DEVICE),
    )
    cache_len = padded_len

    # --- Canvas generation loop ---
    for _canvas_idx in range(max_canvases):
        if all(finished):
            break

        canvas_pos_start = cache_len
        canvas_position_ids = (
            torch.arange(
                canvas_pos_start, canvas_pos_start + canvas_length, dtype=torch.long
            )
            .unsqueeze(0)
            .expand(batch_size, -1)
            .to(DEVICE)
        )
        decoder_attn_mask = _build_decoder_mask(
            canvas_length, batch_size, cache_len, prompt_offsets, dtype, max_cache_len
        ).to(DEVICE)

        decoder_cache_index = make_cache_index(cache_len, canvas_length, device=DEVICE)

        # Initialize canvas + reset stopping criteria
        current_canvas = (
            sampler.initialize_canvas(batch_size, device="cpu").to(DEVICE).contiguous()
        )
        soft_conditioning = None  # [B, 256, H] CPU→Spyre, built each step
        argmax_canvas = current_canvas.clone()
        stopping_criteria.reset()

        # --- Denoising loop ---
        for step_idx in range(max_denoising_steps, 0, -1):
            logits = _run_decoder_forward(
                model,
                current_canvas,
                canvas_position_ids,
                decoder_attn_mask,
                key_caches,
                value_caches,
                decoder_cache_index,
                soft_conditioning,
            )

            logits_cpu = logits.to("cpu")
            temperature = t_min + (t_max - t_min) * (step_idx / max_denoising_steps)
            processed_logits = logits_cpu / temperature

            # Sample denoiser canvas with temperature-scaled logits
            probs = torch.softmax(processed_logits, dim=-1, dtype=torch.float32)
            denoiser_canvas = (
                torch.multinomial(probs.view(-1, vocab_size), num_samples=1)
                .squeeze(-1)
                .view(batch_size, canvas_length)
            )
            new_argmax = torch.argmax(processed_logits, dim=-1)

            # HF acceptance + renoising (uses processed logits for entropy bound)
            accepted = sampler.accept_canvas(
                current_canvas.cpu(), denoiser_canvas, processed_logits, step_idx
            )
            current_canvas = (
                sampler.renoise_canvas(accepted, step_idx).to(DEVICE).contiguous()
            )
            argmax_canvas = new_argmax.to(DEVICE)

            # Self-conditioning: softmax(logits) @ embed_weight on Spyre.
            # logits_cpu stays on CPU; _make_soft_embeddings moves probs to Spyre
            # and runs the matmul there, returning a [B, 256, H] Spyre tensor.
            soft_conditioning = _make_soft_embeddings(model, processed_logits, dtype)

            # HF stopping criteria returns a [B] bool tensor — one flag per
            # batch item.  Only break when every item wants to stop; a plain
            # ``if tensor:`` with B>1 raises "Boolean value of Tensor with
            # more than one element is ambiguous".
            if stopping_criteria(new_argmax, processed_logits).all():
                break

        # Append accepted canvas
        new_tokens = argmax_canvas.cpu()
        for b in range(batch_size):
            if not finished[b]:
                generated_ids[b].extend(new_tokens[b].tolist())
                if eos_ids and any(t in eos_ids for t in new_tokens[b].tolist()):
                    finished[b] = True

        # Encode canvas into KV cache for next AR step
        _run_encoder_forward(
            model,
            new_tokens.to(DEVICE),
            canvas_position_ids,
            build_prefill_mask(
                batch_size, canvas_length, max_cache_len, prompt_offsets, dtype=dtype
            ).to(DEVICE),
            key_caches,
            value_caches,
            make_cache_index(cache_len, canvas_length, device=DEVICE),
        )
        cache_len += canvas_length

    # Return only the generated tokens (strip the block-padded prompt prefix)
    # as a tensor of shape [B, total_generated_tokens].
    generated_only = [ids[padded_len:] for ids in generated_ids]
    max_len = max(len(ids) for ids in generated_only)
    out = torch.zeros(batch_size, max_len, dtype=torch.long)
    for b, ids in enumerate(generated_only):
        out[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


# ---------------------------------------------------------------------------
# Custom loader + prepare_for_spyre
# ---------------------------------------------------------------------------


def _apply_tp_sharding(model):
    """Slice colwise/rowwise attention and MLP weights by rank for tensor parallelism.

    Implements standard Megatron-LM column/row parallel linear sharding:
      - colwise (q_proj, k_proj, v_proj, gate_proj, up_proj): slice weight rows
        (output features) → each rank keeps ``out_features // tp_size`` rows.
      - rowwise (o_proj, down_proj): slice weight columns (input features) →
        each rank keeps ``in_features // tp_size`` columns.

    The norms (q_norm, k_norm, v_norm) are replicated — each rank's per-head norm
    operates on its own head shard; no communication needed.

    lm_head, embed_tokens, and self_conditioning are intentionally replicated:
      - lm_head is padded by pad_lm_head after load; sharding fights that.
      - embed_tokens is a lookup table; no matmul all-reduce needed.
      - self_conditioning runs in eager outside compiled blocks; an all-reduce
        there would try to communicate on Spyre tensors outside torch.compile,
        which hangs (no Spyre dist backend).

    Modifies weights **in-place** on all ranks.  KV-cache shapes are derived from
    the sliced weight shapes in ``_kv_shapes_for_model`` — no separate fixup needed.
    """
    import os

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return
    rank = int(os.environ.get("RANK", "0"))

    cfg = text_config(model.config)
    num_layers = cfg.num_hidden_layers

    def _slice_colwise(linear):
        w = linear.weight.data
        chunk = w.shape[0] // world_size
        linear.weight = nn.Parameter(
            w[rank * chunk : (rank + 1) * chunk].clone(), requires_grad=False
        )
        if linear.bias is not None:
            b = linear.bias.data
            linear.bias = nn.Parameter(
                b[rank * chunk : (rank + 1) * chunk].clone(), requires_grad=False
            )

    def _slice_rowwise(linear):
        w = linear.weight.data
        chunk = w.shape[1] // world_size
        linear.weight = nn.Parameter(
            w[:, rank * chunk : (rank + 1) * chunk].clone(), requires_grad=False
        )
        # bias is added after the all-reduce; keep it only on rank 0 to avoid
        # scaling it by world_size (same convention as Megatron-LM).
        if linear.bias is not None and rank != 0:
            linear.bias = None

    for prefix_obj in (
        model.model.encoder.language_model,
        model.model.decoder,
    ):
        for i in range(num_layers):
            layer = prefix_obj.layers[i]
            attn = layer.self_attn
            _slice_colwise(attn.q_proj)
            _slice_colwise(attn.k_proj)
            if attn.v_proj is not None:  # absent on k_eq_v (full_attention) layers
                _slice_colwise(attn.v_proj)
            _slice_rowwise(attn.o_proj)
            _slice_colwise(layer.mlp.gate_proj)
            _slice_colwise(layer.mlp.up_proj)
            _slice_rowwise(layer.mlp.down_proj)


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype,
    tp_plan: str | dict[str, str] | None = None,
) -> PreTrainedModel:
    """Custom loader: ``DiffusionGemmaForBlockDiffusion`` is not in AutoModelForCausalLM.

    Always loads to CPU with ``device_map="cpu"``.  TP weight slicing is done in
    ``prepare_for_spyre`` via ``_apply_tp_sharding`` — never via HF's
    ``DistributedConfig``.

    Why not DistributedConfig?  HF's ``RowwiseParallel`` takes a local-inference
    fast path (``should_use_local_tensors`` → True for eval Linear) that calls
    ``dist.all_reduce(output, group=process_group)`` **eagerly** in each module
    forward.  On Spyre there is no ``gloo`` or ``nccl`` backend that can reduce
    Spyre device tensors in eager mode — the call hangs indefinitely.

    Instead, ``_apply_tp_sharding`` slices the weights manually and the compiled
    blocks call ``torch.distributed.all_reduce`` on ``o_proj``/``down_proj``
    outputs **inside** ``torch.compile``.  The Spyre inductor lowers the resulting
    ``c10d_functional.all_reduce`` to ``spyre.all_reduce_async`` — an on-chip
    collective that never leaves the Spyre interconnect.
    """
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaForBlockDiffusion,
    )

    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="cpu",
        use_kernels=False,
    )
    model.eval()
    model.requires_grad_(False)
    return model


def prepare_for_spyre(model):
    """Apply Spyre adaptations to ``DiffusionGemmaForBlockDiffusion`` in-place.

    Steps:
    1. Patch ``DiffusionGemmaRMSNorm`` for the fp16 Spyre path.
    2. Apply TP weight sharding (no-op when WORLD_SIZE == 1).
    3. Build per-type ``PrecomputedRotaryEmbedding`` for encoder and decoder.
    4. Record per-layer KV-cache shapes (reads post-sharding weight shapes).
    5. Pad the LM head.
    6. Compile each layer's attention half and MLP half separately.
       Under TP, the compiled blocks call ``torch.distributed.all_reduce`` on
       ``o_proj``/``down_proj`` outputs; ``torch.compile`` lowers this to
       ``spyre.all_reduce_async`` (on-chip, no PCIe round-trip).
       MoE runs on CPU via the stock HF eager dispatch after each layer.
    """
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        DiffusionGemmaRMSNorm,
    )

    cfg = text_config(model.config)

    # 1. Patch RMSNorm for the fp16 Spyre path.
    _patch_diffusion_gemma_rmsnorm(DiffusionGemmaRMSNorm)

    # 2. TP weight sharding (no-op when WORLD_SIZE == 1 or tp_plan is None).
    _apply_tp_sharding(model)

    # encoder text layers live under model.model.encoder.language_model
    enc_text = model.model.encoder.language_model
    # decoder layers live directly on model.model.decoder
    dec = model.model.decoder
    layer_types = cfg.layer_types

    # 3. Per-type RoPE (Gemma4/DiffusionGemma store per-type inv_freq on the
    #    rotary_emb module as ``<layer_type>_inv_freq`` + ``<layer_type>_attention_scaling``).
    def _build_rope_dict(rotary_emb):
        rope_dict = {}
        for lt in set(layer_types):
            inv_freq = getattr(rotary_emb, f"{lt}_inv_freq")
            scaling = float(getattr(rotary_emb, f"{lt}_attention_scaling", 1.0))
            rope_dict[lt] = PrecomputedRotaryEmbedding(InvFreqShim(inv_freq, scaling))
        return rope_dict

    model._spyre_enc_rope = _build_rope_dict(enc_text.rotary_emb)
    model._spyre_dec_rope = _build_rope_dict(dec.rotary_emb)

    # Set freq-cache dtype to match model weights and prebuild the caches on CPU
    # now, before move_model_to_spyre runs.  The common set_rope_dtype /
    # prebuild_rope_cache helpers only inspect model._spyre_rope and would miss
    # these two per-encoder/decoder dicts entirely, leaving the caches at the
    # default fp16 dtype (wrong for bf16 models) and unbuilt (so the first
    # on-device forward triggers lazy construction inside the compiled graph,
    # corrupting results — the same bug fixed by prebuild_rope_cache for other
    # adapters).
    _model_dtype = next(model.parameters()).dtype
    _context_len = max(
        getattr(cfg, "max_position_embeddings", 0),
        2048,
    )
    for _rope_dict in (model._spyre_enc_rope, model._spyre_dec_rope):
        for _rope in _rope_dict.values():
            _rope.set_dtype(_model_dtype)
            _rope._extend_cache(_context_len)

    # 4. Per-layer KV-cache shapes (reads post-TP-sharding weight shapes)
    kv_shapes = _kv_shapes_for_model(model, cfg)
    model._spyre_kv_shapes = kv_shapes

    # 5. Pad LM head
    pad_lm_head(model)

    # 6. Compile each layer as two halves (attn + mlp).
    #    Under TP, pass the process group so the compiled blocks insert all-reduces.
    #    MoE stays in the HF layer objects and runs on CPU via _finish_layer.
    import os

    import torch.distributed as dist

    tp_group = None
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE but does NOT call
        # init_process_group automatically.  The DistributedConfig path used to
        # do this via initialize_tensor_parallelism → _ensure_torch_distributed.
        # Now that we load on CPU without DistributedConfig we must initialize
        # the process group ourselves before we can use dist.group.WORLD.
        #
        # Spyre requires "cpu:gloo,spyre:spyreccl" so that:
        #   - CPU tensors (e.g. barriers) use gloo
        #   - Spyre tensors inside compiled graphs use spyreccl
        # _ensure_torch_distributed() uses backend_map which has no "spyre"
        # entry and would init with backend=None (wrong).
        if not dist.is_initialized():
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            dist.init_process_group(
                backend="cpu:gloo,spyre:spyreccl",
                rank=rank,
                world_size=world_size,
            )
        tp_group = dist.group.WORLD

    is_kv_eq_v_per_layer = [
        (lt == "full_attention") and (enc_text.layers[i].self_attn.v_proj is None)
        for i, lt in enumerate(layer_types)
    ]

    enc_compiled = []
    dec_compiled = []
    for i, (layer_enc, layer_dec) in enumerate(zip(enc_text.layers, dec.layers)):
        layer_cfg = cfg.per_layer_config[i]
        head_dim = layer_cfg.head_dim
        is_kv_eq_v = is_kv_eq_v_per_layer[i]

        enc_compiled.append(
            _compile_block(
                layer_enc, head_dim, is_kv_eq_v, encoder_mode=True, tp_group=tp_group
            )
        )
        dec_compiled.append(
            _compile_block(
                layer_dec, head_dim, is_kv_eq_v, encoder_mode=False, tp_group=tp_group
            )
        )

    model._spyre_enc_compiled_blocks = enc_compiled
    model._spyre_dec_compiled_blocks = dec_compiled

    # Compile dec_norm + lm_head + softcap together so the norm's [B, S, 1]
    # keepdim intermediate never crosses the eager→compiled boundary.
    # Without this, the norm runs in eager on a Spyre tensor, producing a
    # mis-laid-out result that retiles (and corrupts) when lm_head consumes it.
    dec_norm = dec.norm
    lm_head = model.lm_head
    softcap = getattr(cfg, "final_logit_softcapping", None)

    @torch.compile(dynamic=False)
    def _dec_head(h):
        h = dec_norm(h)
        logits = lm_head(h)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    model._spyre_dec_head = _dec_head

    # Keep MoE submodules on CPU — they use nonzero() + a Python expert loop
    # which cannot run on Spyre. Register them with _spyre_cpu_submodules.
    cpu_submodules = []
    _moe_attr_names = [
        "router",
        "experts",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_2",
        "post_feedforward_layernorm",
    ]
    for i in range(len(enc_text.layers)):
        for attr in _moe_attr_names:
            cpu_submodules.append(f"model.encoder.language_model.layers.{i}.{attr}")
            cpu_submodules.append(f"model.decoder.layers.{i}.{attr}")

    model._spyre_cpu_submodules = cpu_submodules
