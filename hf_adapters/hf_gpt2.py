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
HuggingFace Transformers adapter for GPT-2 models on Spyre.

Covers model_type ``gpt2``: GPT-2 (124M/medium/large/xl), DistilGPT-2,
Cerebras-GPT, and other GPT-2-architecture fine-tunes.

Unlike the RoPE decoders, GPT-2 uses:
  - **learned absolute** position embeddings (``wpe``), added to the token
    embeddings — no RoPE matmul at all (so ``head_dim/2 >= 64`` does not apply);
  - **LayerNorm** (weight + bias), pre-norm;
  - a **fused ``c_attn`` ``Conv1D``** for QKV and ``Conv1D`` everywhere a
    decoder would use ``nn.Linear`` (``Conv1D`` is ``y = x @ W + b`` with
    ``W`` shaped ``[in, out]``, i.e. the transpose of ``nn.Linear``);
  - a GELU MLP (``c_fc`` → ``gelu_new`` → ``c_proj``);
  - the backbone at ``model.transformer`` (not ``model.model``).

``prepare_for_spyre`` rewrites every ``Conv1D`` into an ``nn.Linear`` (so
``torch_spyre.model_utils.load_model_to_spyre`` can apply optimal Linear
layout) and splits the fused ``c_attn`` into separate q/k/v linears, then
compiles one block per layer via the shared ``make_decoder_block`` (the
non-RoPE causal-decoder factory, also used by the OPT/BLOOM/MPT family).

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

from collections.abc import Callable

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
from transformers.pytorch_utils import Conv1D

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    _pad_proj_input_simple,
    _pad_proj_output_simple,
    get_backbone,
    make_decoder_block,
    patch_new_gelu,
    prepare_lm_head_for_spyre,
    run_lm_head,
)


def _conv1d_to_linear(conv: Conv1D) -> nn.Linear:
    """Convert an HF ``Conv1D`` to an equivalent ``nn.Linear``.

    ``Conv1D`` computes ``y = x @ W + b`` with ``W`` of shape ``[in, out]`` and
    ``b`` of shape ``[out]``. ``nn.Linear`` computes ``y = x @ W.T + b`` with
    ``W`` of shape ``[out, in]``, so the weight is the transpose.
    ``load_model_to_spyre`` applies optimal layout only to ``nn.Linear``
    weights, so we convert before moving to device.
    """
    in_features, out_features = conv.weight.shape
    linear = nn.Linear(in_features, out_features, bias=conv.bias is not None)
    linear.weight = nn.Parameter(conv.weight.t().contiguous(), requires_grad=False)
    if conv.bias is not None:
        linear.bias = nn.Parameter(conv.bias.detach().clone(), requires_grad=False)
    return linear


def _split_c_attn(
    c_attn: Conv1D, embed_dim: int
) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    """Split the fused ``c_attn`` ``Conv1D`` ``[H, 3H]`` into q/k/v ``nn.Linear``.

    HF computes ``self.c_attn(x).split(embed_dim, dim=2)`` to obtain query, key,
    value (in that order) along the output dim. The ``Conv1D`` weight is
    ``[H, 3H]`` (in, out) and the bias is ``[3H]``; we slice the output dim into
    three ``[H, H]`` blocks and build a ``nn.Linear`` from each (transposing to
    ``[out, in]``).
    """
    w = c_attn.weight  # [H, 3H]
    b = c_attn.bias  # [3H]

    def _mk(start: int) -> nn.Linear:
        end = start + embed_dim
        linear = nn.Linear(embed_dim, embed_dim, bias=True)
        linear.weight = nn.Parameter(
            w[:, start:end].t().contiguous(), requires_grad=False
        )
        linear.bias = nn.Parameter(b[start:end].detach().clone(), requires_grad=False)
        return linear

    return _mk(0), _mk(embed_dim), _mk(2 * embed_dim)


def _make_compiled_block(
    layer: GPT2Block, scale: float
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Resolve GPT-2's module layout and hand off to ``make_decoder_block``.

    GPT-2 is pre-norm MHA with learned absolute positions (no RoPE), so the
    compiled body is the shared non-RoPE decoder block; only the module names
    are GPT-2-specific (``attn``/``ln_1``/``ln_2``, fused-then-split q/k/v,
    ``c_proj`` for output, ``mlp.{c_fc,act,c_proj}`` for the FFN). The FFN is
    passed decomposed; ``mlp(h)``'s trailing dropout is identity in eval, so
    ``c_proj(act(c_fc(h)))`` is equivalent. ``act`` is the gelu instance already
    patched by ``patch_new_gelu``. ``scale`` uses the original head dimension,
    because padding adds zeros without changing the Q/K dot products.
    """
    attn = layer.attn
    mlp = layer.mlp
    compiled: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        make_decoder_block(
            q_proj=attn.q_proj,
            k_proj=attn.k_proj,
            v_proj=attn.v_proj,
            o_proj=attn.c_proj,
            attn_ln=layer.ln_1,
            ffn_in=mlp.c_fc,
            act=mlp.act,
            ffn_out=mlp.c_proj,
            ffn_ln=layer.ln_2,
            num_heads=attn.num_heads,
            head_dim=attn.head_dim,
            scale=scale,
            pre_ln=True,
        )
    )
    return compiled


def _run_backbone_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    """GPT-2 backbone: token + learned position embeddings, compiled blocks, ln_f.

    Returns ``last_hidden_state`` (no ``lm_head``). ``position_ids`` index the
    learned ``wpe`` table directly — exactly the indices the generate/test
    harness already supplies.
    """
    bb = get_backbone(model)
    h: torch.Tensor = bb.wte(input_ids) + bb.wpe(position_ids)

    compiled_blocks: list[
        Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ] = getattr(model, "_spyre_compiled_blocks")
    for i, compiled_block in enumerate(compiled_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            None,  # selected_freqs — no RoPE
            attn_mask,
            key_caches[i],
            value_caches[i],
            cache_index,
        )

    h = bb.ln_f(h)
    return h


def _run_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    """GPT-2 causal-LM forward: backbone + LM head.

    Crops the logits back to the true vocab size: ``pad_lm_head`` extends the
    head's output dim to a smooth stick count with zero-weight rows, which
    produce logit 0. With GPT-2's fp16 logits those padding rows can outrank
    every real token at some positions and be argmax-selected — an
    out-of-vocab id that then crashes the next ``wte`` lookup. Slicing here
    drops the padding columns so token selection only ever sees real vocab.
    """
    h = _run_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    logits: torch.Tensor = run_lm_head(model, h)
    return logits


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Apply Spyre adaptations to a GPT-2 model in-place.

    Rewrites every ``Conv1D`` to ``nn.Linear`` (splitting the fused ``c_attn``
    into q/k/v), stick-aligns attention heads, pads the LM head vocab, and
    compiles one block per layer with the checkpoint's attention scaling.
    No RoPE module is created — GPT-2 uses learned absolute positions.
    """
    cfg = model.config
    bb = get_backbone(model)
    embed_dim = cfg.n_embd
    num_heads: int = cfg.n_head
    orig_head_dim: int = embed_dim // num_heads
    head_dim: int = ((orig_head_dim + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    scale: float = orig_head_dim**-0.5 if cfg.scale_attn_weights else 1.0

    # Patch the MLP activation (gelu_new / NewGELUActivation) to drop torch.pow
    # on Spyre. Patch the actual instantiated class so we follow whichever GELU
    # variant the config selected (gpt2 default is gelu_new).
    patch_new_gelu(type(bb.h[0].mlp.act))

    for layer in bb.h:
        attn = layer.attn
        attn.q_proj, attn.k_proj, attn.v_proj = _split_c_attn(attn.c_attn, embed_dim)
        attn.c_proj = _conv1d_to_linear(attn.c_proj)
        layer.mlp.c_fc = _conv1d_to_linear(layer.mlp.c_fc)
        layer.mlp.c_proj = _conv1d_to_linear(layer.mlp.c_proj)

        # Non-RoPE SDPA still needs stick-aligned heads. End-pad each head,
        # including projection biases, and the matching output columns.
        if head_dim > orig_head_dim:
            for name in ("q_proj", "k_proj", "v_proj"):
                setattr(
                    attn,
                    name,
                    _pad_proj_output_simple(
                        getattr(attn, name), num_heads, orig_head_dim, head_dim
                    ),
                )
            attn.c_proj = _pad_proj_input_simple(
                attn.c_proj, num_heads, orig_head_dim, head_dim
            )
            attn.head_dim = head_dim

    setattr(model, "_spyre_head_dim", head_dim)

    vocab_size = model.config.vocab_size
    prepare_lm_head_for_spyre(
        model, logits_processor=lambda logits: logits[..., :vocab_size]
    )

    # GPT-2 is MHA (kv heads == attention heads) and its config uses n_head /
    # n_embd rather than the standard num_key_value_heads / head_dim that
    # kv_cache_shapes reads. Set the per-layer KV shapes explicitly so the
    # cache allocator (allocate_kv_caches / prefill) bypasses those lookups.
    kv_shapes: list[tuple[int, int, int]] = [
        (num_heads, head_dim, head_dim) for _ in range(cfg.n_layer)
    ]
    setattr(model, "_spyre_kv_shapes", kv_shapes)

    compiled_blocks: list[
        Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ] = [
        _make_compiled_block(
            layer,
            scale / (index + 1) if cfg.scale_attn_by_inverse_layer_idx else scale,
        )
        for index, layer in enumerate(bb.h)
    ]
    setattr(model, "_spyre_compiled_blocks", compiled_blocks)
