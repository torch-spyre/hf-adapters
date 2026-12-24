# Copyright 2026 The Torch-Spyre Authors.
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
HuggingFace Transformers adapter for GTE and NomicBERT encoders on Spyre.

Supports ``GteConfig`` (e.g. Alibaba-NLP/gte-multilingual-base,
Alibaba-NLP/gte-{base,large}-en-v1.5, Snowflake/snowflake-arctic-embed-m-v2.0)
and ``NomicBertConfig`` (e.g. nomic-ai/nomic-embed-text-v1.5,
Snowflake/snowflake-arctic-embed-m-long). In transformers both are the same
encoder; they differ only in which projections carry a bias (GTE: Q/K/V/O and
``down_proj``; NomicBERT: none), which the shared HF modules already encode.

Differences from BERT (``hf_bert``) honored here:

- **RoPE**, not absolute position embeddings: the embeddings are word (+
  token-type) followed by LayerNorm, and positions enter only through RoPE on
  Q/K (full head dim, ``rotate_half`` layout). Static RoPE variants
  (``default``, ``linear``) are frozen into ``PrecomputedRotaryEmbedding``;
  sequence-length-dependent ones (``dynamic``, e.g. nomic-embed-text-v1) are
  rejected by ``reject_dynamic_rope``.
- **Gated MLP**: ``down_proj(act(gate_proj(x)) * up_proj(x))`` (GELU for GTE,
  SiLU for NomicBERT) instead of BERT's ``intermediate -> output``.
- **head_dim = 64** in every published checkpoint, so ``head_dim / 2 = 32`` is
  below one Spyre stick and Q/K/V/O are padded 64 -> 128 with
  ``pad_attention_heads`` (interleaved for Q/K so RoPE still lines up); SDPA
  keeps the original ``1/sqrt(64)`` scale.
- **Optional token-type table**: gte-base-en-v1.5 has ``type_vocab_size = 0``
  (no table), gte-multilingual-base has a one-row table, NomicBERT has two
  rows; ``add_token_type_embedding`` handles the table when present.

The block is post-LN like BERT: ``h = LN(h + attn(h)); h = LN(h + mlp(h))``.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.models.gte.modeling_gte import GteLayer
from transformers.models.nomic_bert.modeling_nomic_bert import NomicBertLayer

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedModelError,
    add_token_type_embedding,
    apply_rope_matmul,
    compile_block,
    get_backbone,
    pad_attention_heads,
    reject_dynamic_rope,
)

_is_encoder_only = True

EncoderLayer = GteLayer | NomicBertLayer


def _encoder_layers(backbone: torch.nn.Module) -> list[EncoderLayer]:
    """The backbone's encoder layers, narrowed from ``nn.ModuleList``."""
    stack = backbone.layers
    if not isinstance(stack, torch.nn.ModuleList):
        raise SpyreUnsupportedModelError("Expected an encoder layer ModuleList")
    layers: list[EncoderLayer] = []
    for layer in stack:
        if not isinstance(layer, (GteLayer, NomicBertLayer)):
            raise SpyreUnsupportedModelError(
                f"Unexpected encoder layer {type(layer).__name__}"
            )
        layers.append(layer)
    return layers


def _make_compiled_encoder_block(
    layer: EncoderLayer, num_heads: int, head_dim: int, orig_head_dim: int
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compile one post-LN encoder layer (RoPE attention + gated MLP).

    Block signature:

        block_forward(hidden_states, attn_mask, selected_freqs) -> hidden_states

    ``head_dim`` is the padded head dim; SDPA scales by ``1/sqrt(orig_head_dim)``
    because the padded entries are zero on both sides of Q·K^T.
    """
    attn = layer.self_attn
    q_proj, k_proj, v_proj, o_proj = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
    attn_ln = layer.post_attention_layernorm
    mlp = layer.mlp
    gate_proj, up_proj, down_proj, act = (
        mlp.gate_proj,
        mlp.up_proj,
        mlp.down_proj,
        mlp.act_fn,
    )
    mlp_ln = layer.post_mlp_layernorm
    sdpa_scale: float = orig_head_dim**-0.5

    def block_forward(
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
        selected_freqs: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        q = (
            q_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
        )
        k = (
            k_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
        )
        v = (
            v_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
        )

        q = apply_rope_matmul(q, selected_freqs)
        k = apply_rope_matmul(k, selected_freqs)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=sdpa_scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        hidden_states = attn_ln(hidden_states + o_proj(attn_out))

        mlp_out = down_proj(act(gate_proj(hidden_states)) * up_proj(hidden_states))
        hidden_states = mlp_ln(hidden_states + mlp_out)
        return hidden_states

    compiled: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = (
        compile_block(block_forward)
    )
    return compiled


def _run_backbone_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    position_ids: torch.Tensor,
    token_type_ids: torch.Tensor,
) -> torch.Tensor:
    """Encoder forward: embeddings + LayerNorm, RoPE freqs, compiled blocks.

    Same contract as ``encoder_backbone_forward`` (the ``prefill_encoder``
    driver); ``position_ids`` index the RoPE cache instead of a position table.
    """
    backbone = get_backbone(model)
    emb = backbone.embeddings
    h: torch.Tensor = emb.word_embeddings(input_ids)
    if emb.token_type_embeddings is not None:
        h = add_token_type_embedding(h, emb, token_type_ids)
    h = emb.LayerNorm(h)
    # Post-LN blocks end on a broadcast against a 1D LayerNorm weight; clone
    # between compiled graphs as ``encoder_backbone_forward`` does.
    h = h.clone() if h.device.type == "spyre" else h

    rope: PrecomputedRotaryEmbedding = getattr(model, "_spyre_rope")
    selected_freqs: torch.Tensor = rope(h, position_ids)

    compiled_blocks: list[
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    ] = getattr(model, "_spyre_compiled_blocks")
    for compiled_block in compiled_blocks:
        h = compiled_block(h, attn_mask, selected_freqs)
        if h.device.type == "spyre":
            h = h.clone()
    return h


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Apply Spyre adaptations to a GTE / NomicBERT encoder in-place.

    1. Reject sequence-length-dependent RoPE.
    2. Pad Q/K/V/O to a stick-aligned head dim (64 -> 128) when needed.
    3. Build the padded ``PrecomputedRotaryEmbedding``.
    4. Compile each encoder layer.
    """
    backbone = get_backbone(model)
    cfg = model.config
    reject_dynamic_rope(backbone.rotary_emb, type(model).__name__)

    num_heads: int = cfg.num_attention_heads
    orig_head_dim: int = getattr(cfg, "head_dim", None) or cfg.hidden_size // num_heads
    if orig_head_dim % 2 != 0:
        raise SpyreUnsupportedModelError(f"head_dim must be even, got {orig_head_dim}")
    # The RoPE reshape needs head_dim / 2 >= BLOCK_SIZE.
    head_dim: int = ((orig_head_dim + 2 * BLOCK_SIZE - 1) // (2 * BLOCK_SIZE)) * (
        2 * BLOCK_SIZE
    )
    layers: list[EncoderLayer] = _encoder_layers(backbone)
    if head_dim > orig_head_dim:
        pad_attention_heads(
            model, layers, orig_head_dim, head_dim, num_heads, num_heads
        )
    else:
        setattr(model, "_spyre_head_dim", head_dim)

    setattr(
        model,
        "_spyre_rope",
        PrecomputedRotaryEmbedding(backbone.rotary_emb, padded_head_dim=head_dim),
    )
    compiled_blocks = [
        _make_compiled_encoder_block(layer, num_heads, head_dim, orig_head_dim)
        for layer in layers
    ]
    setattr(model, "_spyre_compiled_blocks", compiled_blocks)
