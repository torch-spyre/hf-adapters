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
HuggingFace Transformers adapter for T5 *encoder* embedding models on Spyre.

Supports ``T5Config`` checkpoints used as sentence embedders through
``T5EncoderModel`` (e.g. sentence-transformers/sentence-t5-base,
sentence-transformers/gtr-t5-base, ai-forever/FRIDA). sentence-transformers
loads ``T5EncoderModel`` for ``T5Config``; ``load_hf_model`` below does the
same, so the decoder weights are never materialized and the stock CPU
reference and the Spyre model are the same class.

Differences from the BERT-style encoders (``hf_bert`` / ``hf_mpnet``):

- **Pre-LN** blocks: ``h += attn(ln(h)); h += ffn(ln(h))``, with a final
  ``encoder.final_layer_norm`` after the last block (run inside the last
  compiled block).
- **T5LayerNorm** is RMSNorm (no mean subtraction, no bias, fp32 variance);
  used as stock HF inside the compiled region.
- **No absolute positions and no 1/sqrt(d) scaling**: T5 folds the scaling
  into its weights, so SDPA runs with ``scale=1.0``. Position information
  comes only from a learned relative-position bias (T5 log-bucket scheme),
  stored in block 0 and shared by every layer. The bias is built on CPU (same
  reason as ``hf_mpnet._compute_position_bias``) and folded into the additive
  attention mask, so the compiled block takes no extra argument.
- **FFN**: ReLU ``wi -> wo`` (T5 v1.0: sentence-t5, gtr-t5) or gated
  ``act(wi_0) * wi_1 -> wo`` (T5 v1.1: FRIDA, it5), selected by
  ``config.is_gated_act``. ``gelu_new`` is patched via ``patch_new_gelu`` so
  its ``x**3`` lowers on Spyre.
- **Runs in bf16**: T5's residual stream outgrows fp16 (~1.2e5 at the last
  block of sentence-t5-base, ~2e5 for FRIDA; fp16 tops out at 65504). Stock
  HF survives fp16 only because ``_keep_in_fp32_modules = ["wo"]`` silently
  turns the residual stream fp32; an all-fp16 run drops to per-token cosine
  0.98 (sentence-t5-base) / 0.93 (FRIDA) vs fp32. ``auto_spyre_model``
  therefore resolves every ``model_type == "t5"`` checkpoint to bf16, which
  tracks fp32 at cosine >= 0.9997. If a caller forces fp16 anyway, the
  compiled block applies stock HF's fp16 ``inf`` clamp after each sub-layer.
"""

import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, T5EncoderModel
from transformers.activations import NewGELUActivation
from transformers.models.t5.modeling_t5 import (
    T5Attention,
    T5Block,
    T5DenseActDense,
    T5DenseGatedActDense,
    T5LayerFF,
    T5LayerNorm,
    T5LayerSelfAttention,
)

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    SpyreUnsupportedModelError,
    compile_block,
    get_backbone,
    patch_new_gelu,
)
from hf_adapters.hf_mpnet import _relative_position_bucket

_is_encoder_only = True

# Same bound stock HF uses when it clamps fp16 hidden states that overflowed
# (``T5Block.forward``): finite values stay untouched, ``inf`` becomes finite.
_FP16_CLAMP: float = torch.finfo(torch.float16).max - 1000

CompiledBlock = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _encoder_blocks(backbone: T5EncoderModel) -> list[T5Block]:
    """The encoder's ``T5Block`` stack, narrowed from ``nn.ModuleList``."""
    blocks: list[T5Block] = []
    for block in backbone.encoder.block:
        if not isinstance(block, T5Block):
            raise SpyreUnsupportedModelError(
                f"Unexpected T5 encoder layer {type(block).__name__}"
            )
        blocks.append(block)
    return blocks


def _block_layers(block: T5Block) -> tuple[T5LayerSelfAttention, T5LayerFF]:
    """A block's self-attention and feed-forward sub-layers.

    Encoder blocks have exactly these two (decoder blocks add cross-attention
    in between, which ``T5EncoderModel`` never builds).
    """
    self_attn_layer = block.layer[0]
    ff_layer = block.layer[-1]
    if not isinstance(self_attn_layer, T5LayerSelfAttention) or not isinstance(
        ff_layer, T5LayerFF
    ):
        raise SpyreUnsupportedModelError("Unexpected T5 encoder block layout")
    return self_attn_layer, ff_layer


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype = torch.float16,
    trust_remote_code: bool | None = None,
) -> T5EncoderModel:
    """Load only the encoder stack, as sentence-transformers does for T5."""
    from hf_adapters._model_loading import model_subfolder

    model: T5EncoderModel = T5EncoderModel.from_pretrained(
        model_path,
        subfolder=model_subfolder(model_path),
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
        use_kernels=False,
    )
    return model


def _compute_position_bias(
    backbone: T5EncoderModel, qlen: int, *, device: str | torch.device | None = None
) -> torch.Tensor:
    """Bidirectional T5 relative-position bias ``[1, n_heads, qlen, qlen]``.

    Mirrors ``T5Attention.compute_bias`` for the encoder (``bidirectional=True``)
    but buckets and indexes the tiny ``[num_buckets, n_heads]`` table on CPU,
    then moves the result to ``device`` (``DEVICE`` by default). See
    ``hf_mpnet._compute_position_bias`` for why the lookup must stay on CPU.
    The bucket function is shared with MPNet: both use T5's bidirectional
    log-bucket scheme (positive relative positions in the upper half).
    """
    attn: T5Attention = _block_layers(_encoder_blocks(backbone)[0])[0].SelfAttention
    positions: torch.Tensor = torch.arange(qlen, dtype=torch.long)
    relative_position: torch.Tensor = positions[None, :] - positions[:, None]
    buckets: torch.Tensor = _relative_position_bucket(
        relative_position,
        num_buckets=attn.relative_attention_num_buckets,
        max_distance=attn.relative_attention_max_distance,
    )
    table: torch.Tensor = attn.relative_attention_bias.weight.detach().to("cpu")
    bias: torch.Tensor = table[buckets].permute(2, 0, 1).unsqueeze(0).contiguous()
    return bias.to(DEVICE if device is None else device)


def _make_compiled_encoder_block(
    block: T5Block, final_layer_norm: T5LayerNorm | None
) -> CompiledBlock:
    """Compile one T5 encoder block (pre-LN self-attention + pre-LN FFN).

    ``final_layer_norm`` is passed only for the last block, so the stack's
    closing RMSNorm runs on device inside the same compiled graph.
    """
    self_attn_layer, ff_layer = _block_layers(block)
    attn: T5Attention = self_attn_layer.SelfAttention
    num_heads: int = attn.n_heads
    head_dim: int = attn.key_value_proj_dim
    q_proj, k_proj, v_proj, o_proj = attn.q, attn.k, attn.v, attn.o
    attn_ln = self_attn_layer.layer_norm
    ffn_ln = ff_layer.layer_norm
    dense: T5DenseActDense | T5DenseGatedActDense = ff_layer.DenseReluDense

    def _clamp(hidden_states: torch.Tensor) -> torch.Tensor:
        # Static at trace time: only fp16 graphs carry the clamp.
        if hidden_states.dtype == torch.float16:
            return torch.clamp(hidden_states, min=-_FP16_CLAMP, max=_FP16_CLAMP)
        return hidden_states

    def block_forward(
        hidden_states: torch.Tensor, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        normed = attn_ln(hidden_states)
        # ``.contiguous()`` after the transpose is required on Spyre (see
        # ``make_encoder_block``).
        q = (
            q_proj(normed)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            k_proj(normed)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            v_proj(normed)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        # ``attn_mask`` already carries the relative-position bias; T5 does
        # not scale Q·K^T.
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=1.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        hidden_states = _clamp(hidden_states + o_proj(attn_out))

        normed = ffn_ln(hidden_states)
        if isinstance(dense, T5DenseGatedActDense):
            ffn_h = dense.act(dense.wi_0(normed)) * dense.wi_1(normed)
        else:
            ffn_h = dense.act(dense.wi(normed))
        # Stock HF keeps ``wo`` in fp32 (``_keep_in_fp32_modules``) and casts
        # the activations up to it; on Spyre every weight is fp16 and this is
        # a no-op.
        ffn_out = dense.wo(ffn_h.to(dense.wo.weight.dtype))
        hidden_states = _clamp(hidden_states + ffn_out.to(hidden_states.dtype))

        if final_layer_norm is not None:
            hidden_states = final_layer_norm(hidden_states)
        return hidden_states

    compiled: CompiledBlock = compile_block(block_forward)
    return compiled


def _run_backbone_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    position_ids: torch.Tensor,
    token_type_ids: torch.Tensor,
) -> torch.Tensor:
    """T5 encoder forward: token embedding, then the compiled blocks.

    ``position_ids`` and ``token_type_ids`` are unused (T5 has neither table);
    they are kept so ``prefill_encoder`` can call every encoder adapter the
    same way. The relative-position bias is added into ``attn_mask`` once and
    reused by every block, as stock HF shares block 0's bias.
    """
    backbone: T5EncoderModel = get_backbone(model)
    h: torch.Tensor = backbone.encoder.embed_tokens(input_ids)
    h = h.clone() if h.device.type == "spyre" else h

    qlen: int = input_ids.shape[1]
    pos_bias: torch.Tensor = _compute_position_bias(
        backbone, qlen, device=attn_mask.device
    ).to(attn_mask.dtype)
    attn_mask = attn_mask + pos_bias

    compiled_blocks: list[CompiledBlock] = getattr(model, "_spyre_compiled_blocks")
    for compiled_block in compiled_blocks:
        h = compiled_block(h, attn_mask)
        if h.device.type == "spyre":
            h = h.clone()
    return h


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Apply Spyre adaptations to a ``T5EncoderModel`` in-place.

    Builds one compiled block per encoder layer (the last one also applies
    ``final_layer_norm``) and stores them on ``model._spyre_compiled_blocks``.
    """
    backbone = get_backbone(model)
    if not isinstance(backbone, T5EncoderModel):
        raise SpyreUnsupportedModelError(
            f"hf_t5 supports T5EncoderModel only, got {type(backbone).__name__}"
        )
    cfg = model.config
    if cfg.d_kv % BLOCK_SIZE != 0:
        raise SpyreUnsupportedModelError(
            f"T5 adapter requires d_kv ({cfg.d_kv}) to be a multiple of "
            f"BLOCK_SIZE ({BLOCK_SIZE})"
        )

    blocks: list[T5Block] = _encoder_blocks(backbone)
    if any(
        isinstance(_block_layers(block)[1].DenseReluDense.act, NewGELUActivation)
        for block in blocks
    ):
        patch_new_gelu(NewGELUActivation)

    final_layer_norm: T5LayerNorm = backbone.encoder.final_layer_norm
    last: int = len(blocks) - 1
    compiled_blocks: list[CompiledBlock] = [
        _make_compiled_encoder_block(block, final_layer_norm if index == last else None)
        for index, block in enumerate(blocks)
    ]
    setattr(model, "_spyre_compiled_blocks", compiled_blocks)
