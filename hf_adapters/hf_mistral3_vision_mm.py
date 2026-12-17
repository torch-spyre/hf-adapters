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
Combined (two-tower) HuggingFace adapter for Mistral3 Vision models on Spyre.

Where ``hf_mistral3`` extracts only the text backbone (text-only causal LM,
used by ``AutoSpyreModelForCausalLM``), this module loads BOTH towers from the
multimodal checkpoint via ``AutoModelForImageTextToText`` and runs the full
image→text pipeline. It is the adapter behind
``AutoSpyreModelForImageTextToText``.

    pixel_values ──► Pixtral vision tower         (hf_pixtral_vision, Spyre)
                       │  last_hidden_state [B, P, hidden]  (selected layer)
                       ▼
                     RMSNorm + PatchMerger + linear projector  (stock, CPU)
                       │  image_features [num_img_tokens, text_hidden]
                       ▼
    input_ids ──► text embeddings ──► scatter into <image> slots
                       │  inputs_embeds [B, L, text_hidden]
                       ▼
                     Mistral text decoder           (hf_mistral3 blocks, Spyre)
                       ▼
                     logits

Covers two text-backbone variants of ``Mistral3ForConditionalGeneration``,
both sharing the Pixtral vision tower but distinguished by their
``text_config.model_type``:

- ``"mistral"``     — e.g. ``mistralai/Mistral-Small-3.1-24B-Instruct-2503``
  and ``mistralai/Mistral-Small-3.2-24B-Instruct-2506`` (uses ``MistralRMSNorm``)
- ``"ministral3"``  — e.g. ``mistralai/Ministral-3-14B-Instruct-2512``
  (blocked-FP8 checkpoint, dequantized on load; uses ``Ministral3RMSNorm``)

Mistral3 uses a **flat single-injection** pattern (contrast with Granite
Vision's deepstack multi-layer injection):

1. Run the Pixtral vision tower once with ``output_hidden_states=True``.
2. Select the configured ``vision_feature_layer`` (or last layer).
3. Apply ``multi_modal_projector`` (RMSNorm → PatchMerger → linear × 2)
   on CPU to produce ``image_features``.
4. Zero the ``<image>`` token slots in the text embeddings via a CPU-built
   0/1 keep-mask multiply (workaround #2 — ``aten::masked_fill_`` not yet on
   Spyre, torch-spyre#1004), then scatter ``image_features`` into those slots
   via ``masked_scatter`` on Spyre (torch-spyre#3308).
5. Run the full text decoder with the resulting ``inputs_embeds``; no
   further per-layer injection.

Decode steps are pure text (no image re-encoding).

Verified on CPU to match stock ``Mistral3ForConditionalGeneration.generate``
(token-exact, greedy) and ``forward`` (first-token logits cosine ≥ 0.999)
for both ``mistral`` and ``ministral3`` text-backbone variants.
"""

import torch
from transformers import PreTrainedModel

from hf_adapters import hf_pixtral_vision
from hf_adapters.hf_common import (
    DEVICE,
    PrefillContext,
    embed_text_tokens,
    get_backbone,
    get_model_dtype,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    run_lm_head,
)

_GENERATION_INPUT_NAMES: tuple = ("pixel_values", "image_sizes")
_GENERATION_TOKEN_ALIGNED_INPUTS: dict = {}

# ---------------------------------------------------------------------------
# Loading and preparation
# ---------------------------------------------------------------------------


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Prepare BOTH towers of a loaded Mistral3 VLM in-place.

    Vision tower → ``hf_pixtral_vision.prepare_for_spyre`` (compiled pre-LN
    blocks, head padding, device patch-embed, 2D RoPE matrices).
    Text decoder → standard-GQA RoPE/head prep + compiled Mistral blocks +
    padded LM head, mirroring ``hf_mistral3.prepare_for_spyre`` but applied
    against the VLM's nested text backbone. Covers both the ``mistral`` and
    ``ministral3`` text variants.
    """

    # --- Vision tower ---
    hf_pixtral_vision.prepare_for_spyre(model)

    # --- Text decoder ---
    # Re-pin the multi_modal_projector to CPU: the device move via
    # load_model_to_spyre blanket-moves every param; the projector must run
    # on CPU because it processes CPU vision features (same pattern as
    # granite_vision_mm's layerwise_projectors pin).
    if hasattr(model, "model") and hasattr(model.model, "multi_modal_projector"):
        model.model.multi_modal_projector.to("cpu")

    # Do NOT call prepare_standard_gqa: it writes model._spyre_compiled_blocks,
    # which would collide with the vision tower's compiled blocks stored there
    # by hf_pixtral_vision.prepare_for_spyre.  Mirror what hf_granite_vision_mm
    # does: call the constituent parts individually and store text blocks in
    # model._spyre_text_blocks.
    prepare_rope_and_heads(model)
    prepare_lm_head_for_spyre(model)

    backbone = get_backbone(model)
    model._spyre_text_blocks = prepare_standard_gqa_blocks(backbone.layers)
    setattr(model, "_spyre_compiled_norm", torch.compile(backbone.norm, dynamic=False))


# ---------------------------------------------------------------------------
# Vision feature extraction
# ---------------------------------------------------------------------------


def _image_features(model, pixel_values, image_sizes):
    """Run the Pixtral tower + projector → image features for scatter injection.

    Reproduces ``Mistral3Model.get_image_features``:
    1. Run the prepared Pixtral tower with ``output_hidden_states=True``.
    2. Select ``vision_feature_layer`` hidden state(s).
    3. Apply the checkpoint's own ``multi_modal_projector`` on CPU
       (RMSNorm + PatchMerger + two linear layers).

    Returns ``image_features`` ``[total_image_tokens, text_hidden]`` on CPU.
    """
    cfg = model.config
    vision_feature_layer = cfg.vision_feature_layer

    _last_hidden, all_hidden_states = hf_pixtral_vision.prefill_vision_tower(
        model, pixel_values, image_sizes, output_hidden_states=True
    )

    # Select feature layer(s) — all_hidden_states is a tuple indexed from 0
    # (input embeddings after ln_pre) to N (last encoder layer).
    if isinstance(vision_feature_layer, int):
        selected = all_hidden_states[vision_feature_layer]  # [1, P, hidden]
        selected = selected.squeeze(0)  # [P, hidden]
    else:
        parts = [all_hidden_states[i].squeeze(0) for i in vision_feature_layer]
        selected = torch.cat(parts, dim=-1)  # [P, hidden * N]

    # Move to CPU for the projector (CPU module; see prepare_for_spyre note).
    projector = model.model.multi_modal_projector.to("cpu")
    dtype = get_model_dtype(model)
    image_features = projector(selected.to("cpu").to(dtype), image_sizes)
    return image_features  # [total_image_tokens, text_hidden] on CPU


# ---------------------------------------------------------------------------
# Image-token injection
# ---------------------------------------------------------------------------


def _vision_mask(model, input_ids):
    """``[B, L]`` bool mask on CPU, True at ``image_token_index`` positions."""
    return (input_ids == model.config.image_token_index).cpu()


def _inject_image_features(hidden_states, features, vision_mask):
    """Scatter ``features`` into the image-token slots of ``hidden_states``.

    Replaces the old CPU additive-tensor workaround with a native
    ``masked_scatter`` on Spyre (torch-spyre#3308).

    The image-token slots are pre-zeroed by the keep-mask multiply in
    ``_prefill_forward`` (workaround #2, torch-spyre#1004 still open), so
    this scatter only needs to write the projected features into those slots.

    Shape contract required by the Spyre ``masked_scatter`` decomposition:
    - mask: ``[B, L, 1]`` bool — broadcasts over the hidden dim (whole-row
      selection); must NOT be expanded to ``[B, L, hidden]``.
    - source: ``[n_image_tokens, hidden]`` (rank-2) — not a flat 1-D tensor.
    Both ``vision_mask`` (CPU bool) and ``features`` (CPU tensor from the
    projector) are moved to device here at the ``masked_scatter`` call.
    ``vision_mask`` is kept CPU until this point to avoid sending a bool
    tensor to Spyre earlier (Spyre does not natively support bool).
    """
    mask_3d = vision_mask.unsqueeze(-1)  # [B, L, 1] on CPU
    return hidden_states.masked_scatter(
        mask_3d.to(hidden_states.device),
        features.to(
            device=hidden_states.device, dtype=hidden_states.dtype
        ),  # [n_image_tokens, hidden]
    )


# ---------------------------------------------------------------------------
# Text backbone forward (embeds-in)
# ---------------------------------------------------------------------------


def _run_text_backbone(
    model,
    inputs_embeds,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
    image_features=None,
    vision_mask=None,
):
    """Mistral text backbone over pre-computed ``inputs_embeds``.

    At prefill ``image_features`` + ``vision_mask`` carry the image injection:
    image-token slots (zeroed at embed time) receive the projected features via
    ``masked_scatter`` on Spyre before the first decoder layer. Decode steps
    pass ``image_features=None`` (pure text).
    """
    h = inputs_embeds

    # Single flat injection before layer 0 (unlike Granite's per-layer deepstack)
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
    return model._spyre_compiled_norm(h)


def _logits_from_embeds(
    model,
    inputs_embeds,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
    image_features=None,
    vision_mask=None,
    input_ids=None,
    *,
    logits_to_keep=0,
):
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
    return run_lm_head(model, h, logits_to_keep=logits_to_keep)


# ---------------------------------------------------------------------------
# Prefill for auto-model generation
# ---------------------------------------------------------------------------


def _prefill_forward(
    *,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    pixel_values: torch.Tensor,
    image_sizes: torch.Tensor,
    logits_to_keep: int = 0,
    prefill_context: PrefillContext | None = None,
) -> torch.Tensor:
    """Shared multimodal prefill: padded ids + image → first-step logits.

    Builds scaled text embeddings, zeroes the ``<image>`` slots, runs the
    Pixtral tower + projector for image features, then runs the Mistral
    decoder once with the features injected before layer 0. By default, returns
    full-sequence logits ``[B, padded_len, padded_vocab]``; generation passes
    ``logits_to_keep=1`` to project only the final row.
    """
    if prefill_context is not None:
        raise ValueError("Mistral3 Vision does not support chunked prefill")
    model_dtype: torch.dtype = get_model_dtype(model)

    inputs_embeds: torch.Tensor = embed_text_tokens(model, input_ids)
    vision_mask: torch.Tensor = _vision_mask(model, input_ids)
    # Zero the <image> slots: multiply by a (0/1) keep factor built on CPU.
    # aten::masked_fill_ is not yet supported on Spyre (torch-spyre#1004);
    # once it lands this can be replaced with inputs_embeds.masked_fill_(…, 0).
    keep = (~vision_mask).to(model_dtype).unsqueeze(-1).to(inputs_embeds.device)
    inputs_embeds = inputs_embeds * keep

    image_feats: torch.Tensor = _image_features(model, pixel_values, image_sizes)

    logits: torch.Tensor = _logits_from_embeds(
        model,
        inputs_embeds.to(DEVICE),
        position_ids.to(DEVICE),
        attention_mask.to(DEVICE),
        key_caches,
        value_caches,
        cache_index=cache_index,
        image_features=image_feats,  # on CPU; _inject_image_features moves to device
        vision_mask=vision_mask,  # CPU bool; _inject_image_features moves to device
        logits_to_keep=logits_to_keep,
    )
    return logits
