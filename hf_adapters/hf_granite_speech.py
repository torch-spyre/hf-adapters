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
Spyre adapter for Granite Speech (speech -> text). Draft: see the module notes below.

    input_features [B, T, 160] (host feature extractor)
      -> Conformer encoder, 16 blocks                (Spyre, one compiled fn per block)
      -> mid-layer CTC head after block 8            (Spyre)
      -> Q-Former projector                          (Spyre; query expanded per window)
      -> audio embeds [B, T/5, 2048], injected at the <|audio|> tokens
      -> Granite decoder + LM head                   (Spyre, hf_granite path)

Encoder rewrites (each is exact math, checked against the stock block on CPU):

- **Time padding, kept at zero.** The sequence is padded once, on the host, to a
  whole number of 200-frame attention blocks (1247 -> 1400) and every block
  multiplies its output by a 0/1 time mask, so padded frames stay 0. The only ops
  that mix frames are attention (padded keys are masked) and the depthwise conv
  (its input is masked, so it sees zeros past the end, like stock ``F.pad``).
- **Attention.** Stock builds the Shaw rel-pos bias and masks the last block with
  an in-place strided ``masked_fill_`` (``slice_scatter`` step 7 on Spyre). Here
  the rel-pos table ``rel_pos_emb(attention_dists)`` is a precomputed constant per
  layer, the block mask is an additive bias built on the host, and each block's keys
  are padded 200 -> 256 (masked) so the score rows are stick-aligned.
- **Conv module.** Stock permutes to ``[B, C, T]`` for two 1x1 ``Conv1d`` + ``GLU``
  + depthwise ``Conv1d`` (k=15) + ``BatchNorm1d``. Here everything stays ``[B, T, C]``:
  the 1x1 convs are ``Linear``; GLU's two halves are two ``Linear`` (no channel
  split); the depthwise conv is 15 shifted multiply-adds along T with BatchNorm folded
  into the per-channel weights and bias.
- **Mid CTC head.** ``out`` (1024 -> 348) is padded to 384 outputs (bias -1e4, so the
  softmax gives them 0) and ``out_mid`` gets matching zero input columns.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from hf_adapters.hf_common import (
    DEVICE,
    PrefillContext,
    embed_text_tokens,
    get_backbone,
    get_model_dtype,
    load_model_common,
    move_model_to_spyre,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
    text_config,
)

_GENERATION_INPUT_NAMES: tuple = ("input_features", "input_features_mask")
_GENERATION_REQUIRED_INPUT_NAMES: tuple = ("input_features",)
_GENERATION_TOKEN_ALIGNED_INPUTS: dict = {}

# Keys per 200-frame attention block, padded to a stick multiple (masked).
_KEY_PAD = 256
# Additive mask value: large enough that exp() underflows to 0, safe in fp16.
_MASK_NEG = -1.0e4
# Mid-CTC vocab (348) padded to a stick multiple.
_CTC_PAD = 384


# ---------------------------------------------------------------------------
# Encoder math. Device-agnostic: the same functions run compiled on Spyre and
# eager on CPU (for the equivalence check against the stock blocks).
# ---------------------------------------------------------------------------


def _time_mask(num_frames, padded_frames, dtype):
    """``[1, Tp, 1]``: 1 for real frames, 0 for padding."""
    return (torch.arange(padded_frames) < num_frames).to(dtype).view(1, -1, 1)


def _attention_bias(num_frames, context, key_pad, dtype):
    """Additive mask ``[nb, 1, context, key_pad]`` for the block attention.

    Keys ``>= context`` are the 200 -> 256 padding (always masked). In the last
    block, stock masks every (row, col) pair outside ``[:rem, :rem]``.
    """
    nb = math.ceil(num_frames / context)
    rem = num_frames % context
    bias = torch.zeros(nb, 1, context, key_pad)
    bias[..., context:] = _MASK_NEG
    if rem:
        bias[-1, 0, rem:, :] = _MASK_NEG
        bias[-1, 0, :, rem:] = _MASK_NEG
    return bias.to(dtype)


# How the Shaw rel-pos term q . E is computed:
#   "einsum": stock einsum (needs q restickified to c-major; the backend compiler
#             does not support that restickify at this size yet),
#   "cmajor": a second to_q on the c-major-ordered input, so q is produced directly in
#             the bmm's [C, G*H, Dh] order (outer-dim reorder only, no stick change),
#   "cpu":    the q . E bmm on the host behind a graph break.
REL_POS_MODE = "cmajor"


@torch._dynamo.disable
def _rel_pos_cpu(q, rel_cpu):
    """``q . E`` on the host: q ``[G, H, C, Dh]`` (device), E ``[C, kp, Dh]`` fp32 CPU."""
    pos = torch.einsum("bhcd,crd->bhcr", q.cpu().float(), rel_cpu)
    return pos.to(q.dtype).to(q.device)


def _rel_pos(attn, hn, q):
    """``pos[g, h, c, r] = q[g, h, c, :] . E[c, r, :]`` (unscaled), ``[G, H, C, kp]``."""
    if REL_POS_MODE == "cpu":
        return _rel_pos_cpu(q, attn._spyre_rel_pos_cpu)
    if REL_POS_MODE == "einsum":
        return torch.einsum("bhcd,crd->bhcr", q, attn._spyre_rel_pos)
    C, H, Dh = attn.context_size, attn.num_heads, attn.dim_head
    B, Tp, D = hn.shape
    G = B * (Tp // C)
    hn_cm = hn.reshape(G, C, D).transpose(0, 1)  # [C, G, D]
    q_cm = attn.to_q(hn_cm).reshape(C, G * H, Dh)  # [C, G*H, Dh]
    pos = torch.bmm(q_cm, attn._spyre_rel_pos_t)  # [C, G*H, kp]
    return pos.reshape(C, G, H, -1).permute(1, 2, 0, 3)


def _attention(attn, h, tmask, bias):
    """Conformer block attention on a padded ``[B, nb*C, D]`` sequence."""
    C, H, Dh = attn.context_size, attn.num_heads, attn.dim_head
    hn = attn.pre_norm(h) * tmask
    B, Tp, _ = hn.shape
    nb = Tp // C
    q = attn.to_q(hn).reshape(B * nb, C, H, Dh).transpose(1, 2)
    k = attn._spyre_to_k(hn).reshape(B * nb, C, H, Dh).transpose(1, 2)
    v = attn._spyre_to_v(hn).reshape(B * nb, C, H, Dh).transpose(1, 2)
    kp = attn._spyre_rel_pos.shape[1]
    k = F.pad(k, (0, 0, 0, kp - C))
    v = F.pad(v, (0, 0, 0, kp - C))
    pos = _rel_pos(attn, hn, q) * attn.scale
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=pos + bias.repeat(B, 1, 1, 1), scale=attn.scale
    )
    out = out.transpose(1, 2).reshape(B, Tp, H * Dh)
    return attn.to_out(out)


def _conv_module(conv, h, tmask):
    """Conformer conv module in ``[B, T, C]``: LN, GLU, depthwise k (BN folded), SiLU."""
    n = conv.norm(h)
    y = conv._spyre_up_a(n) * torch.sigmoid(conv._spyre_up_g(n))
    y = y * tmask
    pad_l, pad_r = conv.depth_conv.padding
    yp = F.pad(y, (0, 0, pad_l, pad_r))
    Tp = y.shape[1]
    w = conv._spyre_dw_weight  # [K, C], BatchNorm scale folded in
    acc = yp[:, 0:Tp] * w[0]
    for k in range(1, w.shape[0]):
        acc = acc + yp[:, k : k + Tp] * w[k]
    z = F.silu(acc + conv._spyre_dw_bias)
    return conv._spyre_down(z)


def _conformer_block(blk, h, tmask, bias):
    h = 0.5 * blk.ff1(h) + h
    h = _attention(blk.attn, h, tmask, bias) + h
    h = _conv_module(blk.conv, h, tmask) + h
    h = 0.5 * blk.ff2(h) + h
    return blk.post_norm(h) * tmask


def _input_linear(enc, x, tmask):
    return enc.input_linear(x) * tmask


def _ctc_mid(enc, h, tmask):
    """``h + out_mid(softmax(out(h)))`` with the 348-way softmax padded to 384."""
    probs = torch.softmax(enc._spyre_ctc_out(h), dim=-1)
    return (h + enc._spyre_ctc_out_mid(probs)) * tmask


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


def _linear_from(weight, bias):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    lin.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
    return lin.to(weight.dtype)


@torch.no_grad()
def prepare_encoder(enc, key_pad=_KEY_PAD, ctc_pad=_CTC_PAD):
    """Attach the precomputed / re-shaped encoder parameters (in place, on CPU).

    Runs before the model moves to Spyre, so everything is registered as
    submodules / buffers and moves with the model.
    """
    dists = enc.attention_dists
    for blk in enc.layers:
        attn = blk.attn
        C = attn.context_size
        rel = attn.rel_pos_emb.weight[dists]  # [C, C, Dh]
        rel = F.pad(rel, (0, 0, 0, key_pad - C))  # [C, key_pad, Dh]
        attn.register_buffer("_spyre_rel_pos", rel.detach().clone(), persistent=False)
        # [C, Dh, kp] for the "cmajor" bmm (constant, so pre-transposed: no restickify).
        attn.register_buffer(
            "_spyre_rel_pos_t", rel.permute(0, 2, 1).contiguous(), persistent=False
        )
        # Plain attribute (not a buffer): stays fp32 on the host for the "cpu" mode.
        attn._spyre_rel_pos_cpu = rel.float().clone()
        wk, wv = attn.to_kv.weight.chunk(2, dim=0)
        attn._spyre_to_k = _linear_from(wk, None)
        attn._spyre_to_v = _linear_from(wv, None)

        conv = blk.conv
        w_up = conv.up_conv.weight.squeeze(-1)  # [2*inner, D]
        b_up = conv.up_conv.bias
        inner = w_up.shape[0] // 2
        conv._spyre_up_a = _linear_from(w_up[:inner], b_up[:inner])
        conv._spyre_up_g = _linear_from(w_up[inner:], b_up[inner:])
        bn = conv.batch_norm
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)  # [inner]
        dw = conv.depth_conv.conv.weight[:, 0, :]  # [inner, K]
        conv.register_buffer(
            "_spyre_dw_weight", (dw * scale[:, None]).t().contiguous(), persistent=False
        )
        conv.register_buffer(
            "_spyre_dw_bias",
            (bn.bias - bn.running_mean * scale).detach().clone(),
            persistent=False,
        )
        conv._spyre_down = _linear_from(
            conv.down_conv.weight.squeeze(-1), conv.down_conv.bias
        )

    vocab = enc.out.weight.shape[0]
    w_out = F.pad(enc.out.weight, (0, 0, 0, ctc_pad - vocab))
    b_out = F.pad(enc.out.bias, (0, ctc_pad - vocab), value=_MASK_NEG)
    enc._spyre_ctc_out = _linear_from(w_out, b_out)
    w_mid = F.pad(enc.out_mid.weight, (0, ctc_pad - vocab))
    enc._spyre_ctc_out_mid = _linear_from(w_mid, enc.out_mid.bias)


def run_encoder(enc, input_features, compiled=None, keep_padding=False):
    """Encoder forward via the rewrites. ``compiled``: dict of compiled fns (Spyre).

    Returns ``[B, T, D]`` on the encoder's device (padding sliced off).
    """
    dtype = enc.input_linear.weight.dtype
    device = enc.input_linear.weight.device
    B, T, _ = input_features.shape
    C = enc.layers[0].attn.context_size
    key_pad = enc.layers[0].attn._spyre_rel_pos.shape[1]
    Tp = math.ceil(T / C) * C
    x = F.pad(input_features.to("cpu", dtype), (0, 0, 0, Tp - T)).to(device)
    tmask = _time_mask(T, Tp, dtype).to(device)
    bias = _attention_bias(T, C, key_pad, dtype).to(device)

    def call(name, fn, *args):
        if compiled is not None and name in compiled:
            return compiled[name](*args)
        return fn(*args)

    h = call("input_linear", lambda *a: _input_linear(enc, *a), x, tmask)
    for i, blk in enumerate(enc.layers, start=1):
        h = call(
            f"block{i - 1}", lambda *a, b=blk: _conformer_block(b, *a), h, tmask, bias
        )
        if i == enc.num_layers // 2:
            h = call("ctc_mid", lambda *a: _ctc_mid(enc, *a), h, tmask)
    # keep_padding: return the padded [B, Tp, D] (padded frames are exactly 0)
    return h if keep_padding else h[:, :T]


def _compile_encoder(enc):
    """One compiled function per encoder piece (input linear, each block, mid CTC)."""
    fns = {"input_linear": lambda x, m: _input_linear(enc, x, m)}
    for i, blk in enumerate(enc.layers):
        fns[f"block{i}"] = lambda h, m, b, _blk=blk: _conformer_block(_blk, h, m, b)
    fns["ctc_mid"] = lambda h, m: _ctc_mid(enc, h, m)
    return {k: torch.compile(v, dynamic=False) for k, v in fns.items()}


# Run the Q-Former projector compiled on Spyre (True) or as the stock module on the
# host (False). On Spyre the learned query is expanded to every window first: the stock
# forward broadcasts a [1, Q, D] query across the windows, which fails under compile.
PROJECTOR_ON_SPYRE = True


def _projector(proj, h):
    """Stock projector math with the learned query expanded to every 15-frame window."""
    B, T, D = h.shape
    W = proj.window_size
    nb = math.ceil(T / W)
    h = F.pad(h, (0, 0, 0, nb * W - T)).reshape(B * nb, W, D)
    query = proj.query.expand(B * nb, -1, -1)
    out = proj.qformer(
        query_embeds=query,
        encoder_hidden_states=h,
        encoder_attention_mask=None,
        return_dict=True,
    ).last_hidden_state
    return proj.linear(out.reshape(B, nb * W // proj.downsample_rate, -1))


def prepare_for_spyre(model):
    """Prepare the encoder rewrites and the Granite decoder (in place, on CPU)."""
    enc = model.model.encoder
    prepare_encoder(enc)
    model._spyre_encoder_fns = _compile_encoder(enc)
    proj = model.model.projector
    if PROJECTOR_ON_SPYRE:
        model._spyre_projector_fn = torch.compile(
            lambda h: _projector(proj, h), dynamic=False
        )
    else:
        model._spyre_projector_fn = None
        model._spyre_cpu_submodules = ["model.projector"]

    prepare_rope_and_heads(model)
    logits_scaling = text_config(model.config).logits_scaling
    prepare_lm_head_for_spyre(
        model, logits_processor=lambda logits: logits / logits_scaling
    )
    backbone = get_backbone(model)
    model._spyre_text_blocks = prepare_standard_gqa_blocks(backbone.layers, True)
    model._spyre_compiled_norm = torch.compile(backbone.norm, dynamic=False)


def load_model(model_path, dtype=torch.float16):
    from transformers import AutoModelForSpeechSeq2Seq

    model = load_model_common(
        model_path, None, dtype=dtype, auto_model_cls=AutoModelForSpeechSeq2Seq
    )
    import sys

    move_model_to_spyre(model, sys.modules[__name__], dtype)
    return model


# ---------------------------------------------------------------------------
# Audio features -> prefill embeddings -> logits (generation hooks)
# ---------------------------------------------------------------------------


def audio_embeds(model, input_features, input_features_mask=None):
    """Encoder and projector -> ``[N_audio, hidden]`` on CPU."""
    enc = model.model.encoder
    if model._spyre_projector_fn is not None:
        # The projector gets the padded encoder output, so its compiled shape depends only
        # on the 200-frame bucket, not on the clip length. Padded frames are 0, as stock
        # zero-pads; the Q-Former treats each window on its own, so the windows past the
        # clip only add outputs, which are dropped here.
        h = run_encoder(
            enc, input_features, compiled=model._spyre_encoder_fns, keep_padding=True
        )
        proj = model.model.projector
        T = input_features.shape[1]
        n_tok = math.ceil(T / proj.window_size) * (
            proj.window_size // proj.downsample_rate
        )
        feats = model._spyre_projector_fn(h).cpu()[:, :n_tok]  # [B, n_tok, hidden]
    else:
        h = run_encoder(enc, input_features, compiled=model._spyre_encoder_fns)
        proj = model.model.projector
        pdtype = next(proj.parameters()).dtype
        feats = proj(h.cpu().to(pdtype))
    if input_features_mask is not None:
        feats = feats[input_features_mask.cpu()]
    return feats.reshape(-1, feats.shape[-1])


def _prefill_forward(
    *,
    model,
    input_ids,
    position_ids,
    attention_mask,
    key_caches,
    value_caches,
    cache_index,
    input_features,
    input_features_mask=None,
    logits_to_keep=0,
    prefill_context: PrefillContext | None = None,
):
    """Padded ids + audio -> first-step logits (writes the KV caches).

    The audio rows are injected as ``embeds * keep + additive``: ``keep`` zeroes the
    ``<|audio|>`` slots and ``additive`` holds the audio features (times Granite's
    ``embedding_multiplier``, which stock applies to all ``inputs_embeds``),
    scattered on the host. Masked scatter / bool indexing do not lower on Spyre.
    """
    if prefill_context is not None:
        raise ValueError("chunked prefill is not supported for this adapter")
    dtype = get_model_dtype(model)
    feats = audio_embeds(model, input_features, input_features_mask)
    ids = input_ids.cpu()
    audio_mask = ids == model.config.audio_token_id
    n_audio = int(audio_mask.sum())
    if n_audio != feats.shape[0]:
        raise ValueError(
            f"audio tokens {n_audio} != audio features {tuple(feats.shape)}"
        )
    embeds = embed_text_tokens(model, torch.where(audio_mask, 0, ids))
    keep = (~audio_mask).unsqueeze(-1).to(dtype).to(embeds.device)
    hidden = embeds.shape[-1]
    mult = getattr(get_backbone(model), "embedding_multiplier", 1.0)
    additive = torch.zeros(ids.shape[0], ids.shape[1], hidden, dtype=dtype)
    additive[audio_mask] = (feats.float() * mult).to(dtype)
    embeds = embeds * keep + additive.to(embeds.device)
    return _logits_from_embeds(
        model,
        embeds.to(DEVICE),
        position_ids.to(DEVICE),
        attention_mask.to(DEVICE),
        key_caches,
        value_caches,
        cache_index=cache_index,
        logits_to_keep=logits_to_keep,
    )


def _logits_from_embeds(
    model,
    inputs_embeds,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
    input_ids=None,
    *,
    logits_to_keep=0,
):
    h = inputs_embeds
    freqs = model._spyre_rope(h, position_ids)
    for i, block in enumerate(model._spyre_text_blocks):
        h, key_caches[i], value_caches[i] = block(
            h, freqs, attn_mask, key_caches[i], value_caches[i], cache_index
        )
    h = model._spyre_compiled_norm(h)
    return run_lm_head(model, h, logits_to_keep=logits_to_keep)


def generate(model, input_ids, attention_mask=None, **kwargs):
    """Speech -> text generation through the shared multimodal generation loop."""
    import sys

    from hf_adapters.auto_spyre_model import _generate_image_text_to_text

    return _generate_image_text_to_text(
        sys.modules[__name__], model, input_ids, attention_mask=attention_mask, **kwargs
    )
