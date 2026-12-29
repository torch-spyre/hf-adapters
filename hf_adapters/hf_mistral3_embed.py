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

"""Bidirectional Mistral3 multimodal embeddings (Nemotron 3.5 Embed).

Keep the stock Mistral3Model forward: CPU token embeddings, Pixtral feature
selection, patch merger/projector, and image-token scatter. Both transformer
towers run compiled blocks on Spyre. Return token states to CPU for the saved
SentenceTransformers mean-pooling and normalization modules.

The Ministral3 blocks are prefill-only (no KV cache) and retain the checkpoint's
YaRN RoPE and position-dependent Llama 4 query scaling.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3DecoderLayer,
    Ministral3Model,
    get_llama_4_attn_scale,
)
from transformers.models.mistral3.modeling_mistral3 import Mistral3Model
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

from hf_adapters import hf_pixtral_vision
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    PrecomputedRotaryEmbedding,
    SpyreUnsupportedFeatureError,
    SpyreUnsupportedModelError,
    apply_rope_matmul,
    bind_method,
    patch_cpu_inputs,
    reject_dynamic_rope,
)

# ST must retain the joint image/text forward, then move features to CPU for pooling.
_is_encoder_only = True
_preserve_prepared_forward = True
SPYRE_DIMENSION_CONFIGS: tuple[str, ...] = ("text_config", "vision_config")

TextBlock = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


def _make_compiled_block(layer: Ministral3DecoderLayer) -> TextBlock:
    attn = layer.self_attn
    head_dim = attn.head_dim

    def block_forward(
        hidden: torch.Tensor,
        rope: torch.Tensor,
        query_scale: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = hidden.shape
        residual = hidden
        h = layer.input_layernorm(hidden)
        q = attn.q_proj(h).view(batch, length, -1, head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(batch, length, -1, head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(batch, length, -1, head_dim).transpose(1, 2)
        q = apply_rope_matmul(q, rope)
        k = apply_rope_matmul(k, rope)
        q = q * query_scale
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=attn.scaling, enable_gqa=True
        )
        h = residual + attn.o_proj(h.transpose(1, 2).reshape(batch, length, -1))
        output: torch.Tensor = h + layer.mlp(layer.post_attention_layernorm(h))
        return output

    return torch.compile(block_forward, dynamic=False, fullgraph=True)


def _text_mask(
    attention_mask: torch.Tensor | None,
    batch: int,
    length: int,
    pad: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if attention_mask is None:
        attention_mask = torch.ones((batch, length), dtype=torch.bool)
    else:
        attention_mask = attention_mask.cpu()
    if attention_mask.shape == (batch, 1, length, length):
        # Packed decisions have a distinct visibility pattern per query. SDPA
        # supplies a boolean keep mask; eager attention supplies additive bias.
        # Allocate the padded square once. Discarded queries may read real
        # keys to avoid all-masked softmax rows, but padding is never a key.
        mask = torch.zeros((batch, 1, length + pad, length + pad), dtype=dtype)
        mask[..., length:] = -torch.inf
        real = mask[..., :length, :length]
        if attention_mask.dtype == torch.bool:
            real.masked_fill_(~attention_mask, -torch.inf)
        elif attention_mask.is_floating_point():
            real.copy_(attention_mask)
        else:
            raise ValueError("Packed attention requires a boolean or floating mask")
        return mask

    if attention_mask.shape != (batch, length):
        raise ValueError("Expected a 2D key mask or a 4D packed attention mask")
    if not ((attention_mask == 0) | (attention_mask == 1)).all():
        raise ValueError("attention_mask must contain only zeros and ones")
    if not attention_mask.bool().any(dim=-1).all():
        raise ValueError("Each input must have at least one unmasked token")
    valid_keys = F.pad(attention_mask.bool(), (0, pad), value=False)
    mask = torch.zeros((batch, 1, 1, length + pad), dtype=dtype)
    return mask.masked_fill_(~valid_keys[:, None, None, :], -torch.inf)


def _text_forward(
    self: Ministral3Model,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    cache: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs: Any,
) -> BaseModelOutputWithPast | tuple[torch.Tensor]:
    if cache is not None or kwargs.get("past_key_values") is not None or use_cache:
        raise SpyreUnsupportedFeatureError(
            "Bidirectional Ministral3 does not support KV caching"
        )
    if kwargs.get("output_attentions", self.config.output_attentions) or kwargs.get(
        "output_hidden_states", self.config.output_hidden_states
    ):
        raise SpyreUnsupportedFeatureError(
            "Bidirectional Ministral3 returns only the final token states"
        )
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = self.embed_tokens(input_ids.cpu())
    batch, length, _ = inputs_embeds.shape
    if batch == 0 or length == 0:
        raise ValueError("Inputs must contain at least one token")

    padded_length = ((length + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    pad = padded_length - length
    mask = _text_mask(attention_mask, batch, length, pad, inputs_embeds.dtype)
    h = F.pad(inputs_embeds.cpu(), (0, 0, 0, pad)).to(DEVICE)

    if position_ids is None:
        position_ids = torch.arange(length).unsqueeze(0)
    else:
        position_ids = position_ids.cpu()
        if position_ids.shape not in ((1, length), (batch, length)):
            raise ValueError("position_ids must have shape [1 or batch, sequence]")
    positions = F.pad(position_ids, (0, pad))
    ropes: dict[str, PrecomputedRotaryEmbedding] = getattr(self, "_spyre_rope")
    rotary = ropes["full_attention"]
    rotary.set_dtype(h.dtype)
    selected_freqs = rotary(h, positions)
    rope: dict[str, Any] = dict(self.config.rope_parameters or {})
    query_scale = get_llama_4_attn_scale(
        positions,
        rope["llama_4_scaling_beta"],
        rope["original_max_position_embeddings"],
    )
    # A singleton last axis cannot share the rotated Q's Spyre stick layout.
    # Materialize one scale per channel on CPU; heads still broadcast normally.
    query_scale = query_scale.expand(batch, 1, padded_length, self.config.head_dim)
    query_scale = query_scale.contiguous().to(device=DEVICE, dtype=h.dtype)
    mask = mask.to(DEVICE)
    blocks: list[TextBlock] = getattr(self, "_spyre_compiled_blocks")
    for block in blocks:
        h = block(h, selected_freqs, query_scale, mask).clone()
    h = self.norm(h).cpu()[:, :length]
    # Crop on CPU: consumers do dynamic pooling, and no padding escapes this API.
    return_dict: bool | None = kwargs.get("return_dict")
    if return_dict is None:
        return_dict = self.config.return_dict
    return BaseModelOutputWithPast(last_hidden_state=h) if return_dict else (h,)


def _vision_forward(
    self: PixtralVisionModel,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor | list[tuple[int, int]],
    output_hidden_states: bool | int | list[int] | None = None,
    return_dict: bool | None = None,
    **kwargs: Any,
):
    if kwargs.get("output_attentions"):
        raise SpyreUnsupportedFeatureError(
            "Pixtral embeddings do not return attention weights"
        )
    if image_sizes is None or len(pixel_values) != len(image_sizes):
        raise ValueError("Provide one image_sizes entry for each image")
    if isinstance(image_sizes, torch.Tensor):
        image_sizes = image_sizes.cpu()
    if output_hidden_states is None:
        output_hidden_states = self.config.output_hidden_states
    # HF get_image_features passes its layer selection; keep only those states.
    result = hf_pixtral_vision.prefill_vision_tower(
        self, pixel_values.cpu(), image_sizes, output_hidden_states=output_hidden_states
    )
    last, states = result if isinstance(result, tuple) else (result, None)
    last_cpu = last.cpu()
    output = BaseModelOutput(last_hidden_state=last_cpu)
    if states is not None:
        # Preserve HF's sparse tuple and reuse the final state's CPU transfer.
        output["hidden_states"] = tuple(
            (
                (last_cpu if index == len(states) - 1 else h.cpu())
                if h is not None
                else None
            )
            for index, h in enumerate(states)
        )
    if return_dict is None:
        return_dict = self.config.return_dict
    return output if return_dict else output.to_tuple()


def prepare_bidirectional_text(text: Ministral3Model) -> None:
    """Compile the shared Nemotron Embed and Decision text backbone."""
    if not isinstance(text, Ministral3Model) or getattr(text.config, "is_causal", True):
        raise ValueError("Expected a bidirectional Ministral3 backbone")
    cfg = text.config
    reject_dynamic_rope(text.rotary_emb, "Nemotron")
    if cfg.head_dim % (2 * BLOCK_SIZE):
        raise SpyreUnsupportedModelError(
            "Nemotron text head_dim must be a multiple of 128"
        )
    if cfg.sliding_window is not None:
        raise SpyreUnsupportedModelError("Nemotron models require full attention")

    # Store CPU frequency caches outside the module tree, as in EmbeddingGemma 2.
    setattr(
        text,
        "_spyre_rope",
        {"full_attention": PrecomputedRotaryEmbedding(copy.deepcopy(text.rotary_emb))},
    )
    blocks: list[TextBlock] = []
    for layer in text.layers:
        if not isinstance(layer, Ministral3DecoderLayer):
            raise TypeError("Expected Ministral3DecoderLayer")
        blocks.append(_make_compiled_block(layer))
    setattr(text, "_spyre_compiled_blocks", blocks)
    bind_method(text, "forward", _text_forward)


def prepare_for_spyre(model: Mistral3Model) -> None:
    """Patch a stock bidirectional Mistral3Model without replacing its frontend."""
    if not isinstance(model, Mistral3Model):
        raise ValueError("Multimodal embeddings require Mistral3Model (no LM head)")
    if getattr(model, "_spyre_mistral3_embed_prepared", False):
        return
    text = model.language_model
    tower = model.vision_tower
    if not isinstance(tower, PixtralVisionModel):
        raise ValueError("Expected a Pixtral vision tower")
    prepare_bidirectional_text(text)
    hf_pixtral_vision.prepare_for_spyre(tower)
    bind_method(tower, "forward", _vision_forward)
    setattr(
        model,
        "_spyre_cpu_submodules",
        [
            "language_model.embed_tokens",
            "language_model.rotary_emb",
            "multi_modal_projector",
            "vision_tower.patch_conv",
            "vision_tower.ln_pre",
            "vision_tower.rotary_emb",
        ],
    )
    setattr(
        model,
        "_spyre_device_parameter_name",
        "language_model.layers.0.self_attn.q_proj.weight",
    )
    patch_cpu_inputs(model)
    patch_cpu_inputs(model, method_name="get_image_features")
    setattr(model, "_spyre_mistral3_embed_prepared", True)
