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
Combined (two-tower) HuggingFace adapter for Idefics3 VLMs on Spyre.

Targets ``Idefics3ForConditionalGeneration`` (``model_type="idefics3"``), e.g.
``ibm-granite/granite-docling-258M`` (SigLIP-style vision tower + Llama text
decoder). It is the adapter behind ``AutoSpyreModelForImageTextToText`` for
``Idefics3Config``.

    pixel_values [B, T, 3, 512, 512]     (T tiles per image)
      │  drop all-zero padding tiles, flatten to [N, 3, 512, 512]
      ▼
    Conv2d patch embed + position embedding        (stock, CPU)
      │  [N, 1024, 768]
      ▼
    12 pre-LN bidirectional encoder blocks + post-LN   (Spyre)
      │  [N, 1024, 768]
      ▼
    pixel-shuffle (x4) + linear modality projection    (stock connector, CPU)
      │  image_features [N * 64, text_hidden]
      ▼
    input_ids ──► text embeddings ──► scatter into <image> slots
      │  inputs_embeds [B, L, text_hidden]
      ▼
    Llama text decoder (standard GQA blocks)           (Spyre)
      ▼
    logits

Idefics3 uses a **flat single-injection** pattern (like Mistral3): the vision
tower runs once at prefill, its projected features replace the ``<image>``
token embeddings before layer 0, and decode steps are pure text.

Differences from the other two-tower adapters:

- The text decoder lives at ``model.model.text_model`` (not ``language_model``);
  ``hf_common.get_backbone`` resolves it.
- The vision tower is not a ``SiglipVisionModel``: ``Idefics3VisionTransformer``
  has its own NaViT-style position embedding, so the stock ``embeddings``
  module is kept on CPU and called as-is.
- Only fully-valid (unpadded) vision tiles are supported. The Idefics3
  processor emits an all-ones ``pixel_attention_mask`` for the single-resolution
  512x512 tiles it produces; a mask with padding raises
  ``SpyreUnsupportedFeatureError`` rather than silently attending to padding.
"""

import torch
from transformers import Idefics3Config, Idefics3VisionConfig

from hf_adapters.hf_common import (
    DEVICE,
    PrefillContext,
    SpyreUnsupportedFeatureError,
    embed_text_tokens,
    get_backbone,
    get_model_dtype,
    prepare_lm_head_for_spyre,
    prepare_pre_ln_encoder,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
    vision_backbone_forward,
)

# Validate the stick alignment of both towers' hidden/intermediate sizes.
SPYRE_DIMENSION_CONFIGS: tuple[str, ...] = ("text_config", "vision_config")

# Processor outputs consumed by prefill rather than by the generation config.
# ``pixel_attention_mask`` is emitted by the processor but is only validated.
_GENERATION_INPUT_NAMES: tuple = ("pixel_values", "pixel_attention_mask")
_GENERATION_REQUIRED_INPUT_NAMES: tuple = ("pixel_values",)
_GENERATION_TOKEN_ALIGNED_INPUTS: dict = {}

# ---------------------------------------------------------------------------
# Loading and preparation
# ---------------------------------------------------------------------------


def prepare_for_spyre(model) -> None:
    """Prepare BOTH towers of a loaded Idefics3 VLM in-place.

    Vision tower → compiled pre-LN blocks (``prepare_pre_ln_encoder``). The
    patch/position embedding and the connector stay on CPU. Text decoder →
    standard-GQA RoPE/head prep + compiled Llama blocks + padded LM head.
    """
    config = model.config
    if not isinstance(config, Idefics3Config):
        raise TypeError(f"Expected Idefics3Config, got {type(config).__name__}")

    # The checkpoint ships ``use_cache: false`` (a training-time setting) in its
    # generation config. The Spyre generate loop always decodes against a KV
    # cache, and rejects ``use_cache=False`` as an unsupported option.
    if model.generation_config is not None:
        model.generation_config.use_cache = True

    # --- Vision tower ---
    vision = model.model.vision_model
    # Stored under ``_spyre_compiled_blocks`` (read by ``vision_backbone_forward``);
    # the text decoder's blocks go to ``_spyre_text_blocks`` below. The vision head
    # dim is already a stick multiple, so the returned padded dim is unused here.
    vision_config = config.vision_config
    if not isinstance(vision_config, Idefics3VisionConfig):
        raise TypeError(
            f"Expected Idefics3VisionConfig, got {type(vision_config).__name__}"
        )
    model._spyre_compiled_blocks, _ = prepare_pre_ln_encoder(
        vision.encoder, vision_config
    )
    model._spyre_post_layernorm = vision.post_layernorm
    # The Conv2d patch embed + position Embedding and the pixel-shuffle connector
    # do not lower on Spyre; run them on CPU (restored after the device move).
    model._spyre_cpu_submodules = [
        "model.vision_model.embeddings",
        "model.connector",
    ]

    # --- Text decoder ---
    # Do NOT call prepare_standard_gqa: it writes model._spyre_compiled_blocks,
    # which would collide with the vision tower's blocks stored there above.
    prepare_rope_and_heads(model)
    prepare_lm_head_for_spyre(model)

    backbone = get_backbone(model)
    model._spyre_text_blocks = prepare_standard_gqa_blocks(backbone.layers)
    model._spyre_compiled_norm = torch.compile(backbone.norm, dynamic=False)


# ---------------------------------------------------------------------------
# Vision feature extraction
# ---------------------------------------------------------------------------


def _image_features(
    model,
    pixel_values: torch.Tensor,
    pixel_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the vision tower + connector → image features for scatter injection.

    Reproduces ``Idefics3Model.get_image_features`` for fully-valid tiles:
    1. Drop all-zero padding tiles (as stock does) and flatten
       ``[B, T, C, H, W]`` → ``[N, C, H, W]``.
    2. Stock embeddings (CPU) → compiled encoder blocks + post-LN (Spyre).
    3. Stock connector (pixel-shuffle + projection, CPU).

    Returns ``image_features`` ``[N * image_seq_len, text_hidden]`` on CPU.
    """
    if pixel_attention_mask is not None and not bool(pixel_attention_mask.all()):
        raise SpyreUnsupportedFeatureError(
            "Idefics3 on Spyre requires a fully valid pixel_attention_mask; "
            "padded image regions are not supported"
        )
    dtype = get_model_dtype(model)
    batch_size, num_images = pixel_values.shape[:2]
    pixel_values = pixel_values.to(dtype=dtype).flatten(0, 1)
    # Padding tiles (to the batch's max tile count) are exactly zero.
    real = (pixel_values != 0).flatten(1).any(dim=1)
    pixel_values = pixel_values[real].contiguous().cpu()

    inner = model.model
    vision = inner.vision_model
    patch_size: int = vision.config.patch_size
    patch_mask = torch.ones(
        pixel_values.shape[0],
        pixel_values.shape[2] // patch_size,
        pixel_values.shape[3] // patch_size,
        dtype=torch.bool,
    )
    # The embeddings module is a CPU submodule; the encoder runs on Spyre.
    patch_embeds = vision.embeddings(pixel_values, patch_mask)
    hidden = vision_backbone_forward(model, patch_embeds.to(DEVICE))
    features: torch.Tensor = inner.connector(hidden.to("cpu", dtype=dtype))
    return features.reshape(-1, features.shape[-1])


# ---------------------------------------------------------------------------
# Image-token injection
# ---------------------------------------------------------------------------


def _vision_mask(model, input_ids: torch.Tensor) -> torch.Tensor:
    """``[B, L]`` bool mask on CPU, True at ``image_token_id`` positions."""
    mask: torch.Tensor = (input_ids == model.config.image_token_id).cpu()
    return mask


def _inject_image_features(
    hidden_states: torch.Tensor, features: torch.Tensor, vision_mask: torch.Tensor
) -> torch.Tensor:
    """Scatter ``features`` into the image-token slots of ``hidden_states``.

    The image-token slots are pre-zeroed by the keep-mask multiply in
    ``_prefill_forward`` (``aten::masked_fill_`` is not available on Spyre,
    torch-spyre#1004); this scatter writes the projected features into them.

    Shape contract required by the Spyre ``masked_scatter`` decomposition:
    mask ``[B, L, 1]`` bool (broadcast over hidden, never expanded) and source
    ``[n_image_tokens, hidden]`` (rank-2). The bool mask stays on CPU until here.
    """
    mask_3d = vision_mask.unsqueeze(-1)  # [B, L, 1] on CPU
    return hidden_states.masked_scatter(
        mask_3d.to(hidden_states.device),
        features.to(device=hidden_states.device, dtype=hidden_states.dtype),
    )


# ---------------------------------------------------------------------------
# Text backbone forward (embeds-in)
# ---------------------------------------------------------------------------


def _run_text_backbone(
    model,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    image_features: torch.Tensor | None = None,
    vision_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Llama text backbone over pre-computed ``inputs_embeds``.

    At prefill ``image_features`` + ``vision_mask`` carry the image injection
    before the first decoder layer. Decode steps pass ``image_features=None``.
    """
    h = inputs_embeds
    if image_features is not None and vision_mask is not None:
        h = _inject_image_features(h, image_features, vision_mask)

    selected_freqs = model._spyre_rope(h, position_ids)
    for i, compiled_block in enumerate(model._spyre_text_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            selected_freqs,
            attn_mask,
            key_caches[i],
            value_caches[i],
            cache_index,
        )
    normed: torch.Tensor = model._spyre_compiled_norm(h)
    return normed


def _logits_from_embeds(
    model,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    image_features: torch.Tensor | None = None,
    vision_mask: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    *,
    logits_to_keep: int = 0,
) -> torch.Tensor:
    """Run text backbone over embeds + LM head → logits."""
    h = _run_text_backbone(
        model,
        inputs_embeds,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
        image_features=image_features,
        vision_mask=vision_mask,
    )
    logits: torch.Tensor = run_lm_head(model, h, logits_to_keep=logits_to_keep)
    return logits


# ---------------------------------------------------------------------------
# Prefill for auto-model generation
# ---------------------------------------------------------------------------


def _prefill_forward(
    *,
    model,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    pixel_values: torch.Tensor,
    pixel_attention_mask: torch.Tensor | None = None,
    logits_to_keep: int = 0,
    prefill_context: PrefillContext | None = None,
) -> torch.Tensor:
    """Shared multimodal prefill: padded ids + image → first-step logits.

    Builds text embeddings, zeroes the ``<image>`` slots, runs the vision tower
    + connector for image features, then runs the Llama decoder once with the
    features injected before layer 0. By default returns full-sequence logits
    ``[B, padded_len, padded_vocab]``; generation passes ``logits_to_keep=1`` to
    project only the final row.
    """
    if prefill_context is not None:
        raise ValueError("Idefics3 does not support chunked prefill")
    model_dtype: torch.dtype = get_model_dtype(model)

    inputs_embeds: torch.Tensor = embed_text_tokens(model, input_ids)
    vision_mask: torch.Tensor = _vision_mask(model, input_ids)
    # Zero the <image> slots with a (0/1) keep factor built on CPU;
    # aten::masked_fill_ is not yet supported on Spyre (torch-spyre#1004).
    keep = (~vision_mask).to(model_dtype).unsqueeze(-1).to(inputs_embeds.device)
    inputs_embeds = inputs_embeds * keep

    image_feats: torch.Tensor = _image_features(
        model, pixel_values, pixel_attention_mask
    )

    return _logits_from_embeds(
        model,
        inputs_embeds.to(DEVICE),
        position_ids.to(DEVICE),
        attention_mask.to(DEVICE),
        key_caches,
        value_caches,
        cache_index=cache_index,
        image_features=image_feats,  # on CPU; _inject_image_features moves it
        vision_mask=vision_mask,  # CPU bool; _inject_image_features moves it
        logits_to_keep=logits_to_keep,
    )
