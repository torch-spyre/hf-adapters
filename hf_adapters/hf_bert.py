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
HuggingFace Transformers adapter for BERT-family encoder-only models on Spyre.

Supports models with BertConfig (e.g. BAAI/bge-base-en-v1.5,
sentence-transformers/all-MiniLM-L6-v2).

Key differences from decoder adapters:
- No RoPE: absolute learned position embeddings in the embedding table.
- No KV cache: bidirectional full attention, prefill-only.
- No lm_head: returns last_hidden_state directly.
- Block signature: (hidden_states, attn_mask) -> hidden_states (no cache args).
- Norm: nn.LayerNorm (post-attention, residual-then-LN), used as-is.
  ``encoder_backbone_forward`` clones each block's output between
  compiled-block calls — see that function for why.

Usage::

    from hf_adapters import AutoSpyreModel
    from hf_adapters.hf_common import encoder_backbone_forward, prefill_encoder
    from transformers import AutoTokenizer

    model = AutoSpyreModel.from_pretrained("BAAI/bge-base-en-v1.5")
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")

    encoded = tokenizer(["hello", "world"], return_tensors="pt",
                        padding=True, padding_side="right")
    last_hidden_state = prefill_encoder(
        encoder_backbone_forward, model,
        encoded["input_ids"], encoded["attention_mask"],
    )
"""

from transformers import PretrainedConfig

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    SpyreUnsupportedModelError,
    encoder_backbone_forward,
    get_backbone,
    make_encoder_block,
    pad_attention_heads_simple,
    validate_external_encoder,
)


def _make_compiled_encoder_block(layer, runtime=None, layer_idx=None):
    """Resolve BERT's module layout and hand off to ``make_encoder_block``.

    BERT splits attention across ``attention.self`` (Q/K/V) and
    ``attention.output`` (O + post-attn LN); the compiled body itself is
    shared with MPNet via ``make_encoder_block``.
    """
    attn_self = layer.attention.self
    return make_encoder_block(
        attn_module=attn_self,
        q_proj=attn_self.query,
        k_proj=attn_self.key,
        v_proj=attn_self.value,
        o_proj=layer.attention.output.dense,
        attn_ln=layer.attention.output.LayerNorm,
        ffn_in=layer.intermediate.dense,
        act=layer.intermediate.intermediate_act_fn,
        ffn_out=layer.output.dense,
        out_ln=layer.output.LayerNorm,
        num_heads=attn_self.num_attention_heads,
        head_dim=attn_self.attention_head_size,
        runtime=runtime,
        layer_idx=layer_idx,
    )


# Position schemes that stock ``BertModel`` cannot represent. Jina BERT v2
# checkpoints (``jinaai/jina-embeddings-v2-*`` and their re-uploads) declare
# ``model_type: "bert"`` but ship ALiBi attention biases and a GLU MLP that only
# their ``auto_map`` remote code implements. Loaded without that code, stock
# ``BertModel`` drops the GLU weights and randomly initializes the absolute
# position table and the standard MLP, so the result is random on CPU and on
# Spyre alike (and differs between two loads of the same checkpoint).
_UNSUPPORTED_POSITION_EMBEDDING_TYPES: frozenset[str] = frozenset({"alibi"})


def check_spyre_config(config: PretrainedConfig) -> None:
    """Reject BertConfig checkpoints whose architecture stock BertModel lacks.

    Called by ``resolve_adapter_for_config`` once this adapter is selected.
    Raises ``SpyreUnsupportedModelError`` for Jina BERT v2 style configs
    (``position_embedding_type="alibi"``) instead of letting stock
    ``BertModel`` load them with randomly initialized weights.
    """
    position_embedding_type: str | None = getattr(
        config, "position_embedding_type", None
    )
    if position_embedding_type in _UNSUPPORTED_POSITION_EMBEDDING_TYPES:
        architectures: list[str] = list(getattr(config, "architectures", None) or [])
        raise SpyreUnsupportedModelError(
            f"BertConfig with position_embedding_type={position_embedding_type!r} "
            f"(architectures={architectures}) is not stock BERT: it needs the "
            "checkpoint's remote JinaBert code (ALiBi attention, GLU MLP), which "
            "stock BertModel cannot load. hf_bert would compute a model with "
            "randomly initialized weights."
        )


_run_backbone_forward = encoder_backbone_forward
_supports_external_execution = True
_is_encoder_only = True


def prepare_for_spyre(model, *, runtime=None):
    """Apply Spyre adaptations to a BERT-family encoder model in-place.

    Pads attention heads up to a Spyre stick boundary when ``head_dim`` is
    below ``BLOCK_SIZE`` (e.g. all-MiniLM-L6-v2 with head_dim=32 → 64). Then
    walks ``model.encoder.layer``, builds a compiled encoder block for each
    layer, and stores them on ``model._spyre_compiled_blocks``.
    """
    validate_external_encoder(model, runtime)
    backbone = get_backbone(model)
    cfg = model.config
    orig_head_dim = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    stick_aligned_head_dim = (
        (orig_head_dim + BLOCK_SIZE - 1) // BLOCK_SIZE
    ) * BLOCK_SIZE
    if stick_aligned_head_dim > orig_head_dim:
        pad_attention_heads_simple(
            model,
            backbone.encoder.layer,
            orig_head_dim,
            stick_aligned_head_dim,
            cfg.num_attention_heads,
        )

    # Task heads run on device so only their logits leave it; the MLM head is
    # the exception, as its vocab-wide logits outgrow the hidden state.
    if hasattr(model, "cls"):
        model._spyre_cpu_submodules = ["cls"]

    model._spyre_compiled_blocks = [
        _make_compiled_encoder_block(layer, runtime, index)
        for index, layer in enumerate(backbone.encoder.layer)
    ]
