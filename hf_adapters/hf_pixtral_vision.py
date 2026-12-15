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
HuggingFace Transformers adapter for Pixtral vision towers on Spyre.

Targets the ``PixtralVisionModel`` extracted from a Mistral3 multimodal
checkpoint. A Pixtral tower is a **pre-LN, bidirectional, 2D-RoPE**
transformer encoder over a variable-length patch sequence — one image at a
time, with block-diagonal attention so patches only attend within the same
image when batching.

What this adapter handles (the vision *tower* only):

    pixel_values [B, 3, H, W]
      → Conv2d patch embed + 2D-RoPE position table   (CPU)
      → N pre-LN encoder blocks (SDPA, SwiGLU MLP)     (Spyre)
      → last_hidden_state [B, P, hidden]

The multimodal projector and the merge of image features into the text stream
are a separate concern handled by ``hf_mistral3_vision_mm``.

Spyre adaptations:

- The 2D RoPE uses stock HF ``apply_rotary_pos_emb`` with CPU-precomputed
  axial cos/sin. Attention retains its native head dimension and projections.
- The Conv2d patch embed and position-id meshgrid run on CPU; the encoded
  patch embeddings are moved to Spyre before the compiled blocks run.
- The block-diagonal attention mask (each image sees only its own patches) is
  built on CPU as an additive fp16 mask and moved to Spyre.

Usage::

    from hf_adapters.hf_pixtral_vision import load_model, prefill_vision_tower
    model = load_model("mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    # pixel_values: [B, 3, H, W] on CPU; image_sizes: list of (H, W)
    last_hidden = prefill_vision_tower(model, pixel_values, image_sizes)
"""

import math
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.models.pixtral.modeling_pixtral import (
    PixtralVisionModel,
    apply_rotary_pos_emb,
)
from transformers.utils.output_capturing import (
    resolve_hidden_states_indices,
    selected_hidden_states,
)

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    disable_weight_tying,
)

_is_vision_tower = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_pixtral_tower(model):
    """Return the PixtralVisionModel regardless of how the model was loaded.

    Accepts the bare tower (has ``transformer`` + ``ln_pre`` + ``patch_conv``)
    or a multimodal wrapper with it at ``model.model.vision_tower``.
    """
    if hasattr(model, "transformer") and hasattr(model, "patch_conv"):
        return model
    for attr_path in ("vision_tower", "model.vision_tower"):
        obj = model
        ok = True
        for part in attr_path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and obj is not None:
            return obj
    raise ValueError(f"Could not locate a Pixtral vision tower on {type(model)}")


def _pixtral_position_ids(h_patches: int, w_patches: int) -> torch.Tensor:
    """Return row/column coordinates, ``[patches, 2]``, for axial RoPE."""
    rows = torch.arange(h_patches, dtype=torch.long)
    cols = torch.arange(w_patches, dtype=torch.long)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((grid_r.flatten(), grid_c.flatten()), dim=-1)


def _build_pixtral_rope_cos_sin(
    inv_freq: torch.Tensor,
    position_ids: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build stock HF axial RoPE cos/sin on CPU, ordered H-W-H-W."""
    height_freq, width_freq = inv_freq.float().chunk(2)
    freqs = torch.cat(
        (
            position_ids[:, :1].float() * height_freq,
            position_ids[:, 1:].float() * width_freq,
        ),
        dim=-1,
    )
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _make_patch_embed_fn(tower):
    """Build a CPU callable: pixel_values → patch_embeds [total_patches, hidden].

    Pixtral uses a Conv2d patch embedding (``tower.patch_conv``) followed by
    a pre-LN (``tower.ln_pre``). Unlike SigLIP there is no position embedding
    added here — 2D RoPE is applied inside each attention layer. The Conv2d
    weight is snapshot at prepare time so it keeps running on CPU after the
    tower is moved to Spyre.

    Returns a function that accepts ``pixel_values`` (single image, CPU) and
    ``image_size`` (H, W tuple) and returns ``[1, P, hidden]`` patch embeddings
    on CPU.
    """
    conv_weight = tower.patch_conv.weight.detach().cpu()
    conv_bias = (
        tower.patch_conv.bias.detach().cpu()
        if tower.patch_conv.bias is not None
        else None
    )
    stride = tower.patch_conv.stride
    padding = tower.patch_conv.padding
    patch_size = tower.patch_size
    ln_pre_weight = tower.ln_pre.weight.detach().cpu()
    ln_pre_bias = getattr(tower.ln_pre, "bias", None)
    ln_pre_bias = ln_pre_bias.detach().cpu() if ln_pre_bias is not None else None
    ln_pre_eps = tower.ln_pre.variance_epsilon

    def patch_embed(pixel_values, image_size):
        """pixel_values: [1, C, H, W] CPU → [1, P, hidden] CPU."""
        pv = pixel_values.to(conv_weight.dtype).cpu()
        # Conv2d over the padded image; crop to actual patches
        patches = F.conv2d(pv, conv_weight, conv_bias, stride=stride, padding=padding)
        H, W = image_size
        h_patches = H // patch_size
        w_patches = W // patch_size
        patches = patches[:, :, :h_patches, :w_patches]  # [1, hidden, h, w]
        patches = patches.flatten(2).transpose(1, 2)  # [1, P, hidden]
        # Pre-LN (ln_pre is an RMSNorm): apply via F.layer_norm approximation
        # PixtralRMSNorm: hidden = hidden / rms(hidden) * weight
        h = patches.float()
        rms = (h * h).mean(dim=-1, keepdim=True).add(ln_pre_eps).sqrt()
        h = (h / rms).to(conv_weight.dtype) * ln_pre_weight
        if ln_pre_bias is not None:
            h = h + ln_pre_bias
        return h

    return patch_embed


def _build_block_attn_mask(patch_counts, padded_total=None, dtype=torch.float16):
    """Build a block-diagonal additive attention mask on CPU.

    Each image in the batch attends only to its own patches. Returns a
    ``[1, 1, T, T]`` additive mask (0 = attend, ``-inf`` = block), matching the
    convention used by Spyre text adapters.

    When ``padded_total`` is given (> ``sum(patch_counts)``), the sequence has
    been right-padded to a Spyre stick (``BLOCK_SIZE``) multiple — see
    ``prefill_vision_tower``. The pad **columns** are masked with ``-inf`` so no
    real query attends to a pad key (the score matmul over the padded length is
    then math-identical to the unpadded one). Pad **rows** compute garbage
    (all-``-inf`` → NaN softmax) but are cropped off after the blocks and never
    feed a real query, exactly like the BERT encoder path
    (``build_prefill_mask_right_padded``). Each masked cell receives a single
    ``-inf`` (never ``-inf + -inf``), so the merged-NaN hazard does not fire.
    """
    total = sum(patch_counts)
    T = padded_total if padded_total is not None else total
    mask = torch.full((T, T), fill_value=float("-inf"), dtype=dtype)
    start = 0
    for n in patch_counts:
        mask[start : start + n, start : start + n] = 0.0
        start += n
    return mask[None, None, :, :]  # [1, 1, T, T]


def _make_compiled_pixtral_block(layer, num_heads, head_dim, scale):
    """Compiled pre-LN Pixtral encoder block (RMSNorm + RoPE SDPA + SwiGLU MLP).

    Unlike SigLIP (``make_vision_encoder_block``), Pixtral uses:
    - RMSNorm instead of LayerNorm
    - Stock 2D RoPE with precomputed cos/sin passed in
    - SwiGLU MLP (``gate_proj``, ``up_proj``, ``down_proj``)
    - An additive attention mask (block-diagonal; passed in)

    The compiled block signature is:
        block_forward(hidden_states, selected_freqs, attn_mask) -> hidden_states
    """
    attn_norm = layer.attention_norm
    ffn_norm = layer.ffn_norm
    q_proj = layer.attention.q_proj
    k_proj = layer.attention.k_proj
    v_proj = layer.attention.v_proj
    o_proj = layer.attention.o_proj
    gate_proj = layer.feed_forward.gate_proj
    up_proj = layer.feed_forward.up_proj
    down_proj = layer.feed_forward.down_proj
    act_fn = layer.feed_forward.act_fn

    def block_forward(hidden_states, cos, sin, attn_mask):
        bsz, seq_len, _ = hidden_states.shape

        # --- Attention ---
        residual = hidden_states
        h = attn_norm(hidden_states)
        q = q_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

        # Preserve the materialization boundary used for the separate ragged
        # sequence / SDPA issue (#3113) while testing stock RoPE (#3133).
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q = q.contiguous()
        k = k.contiguous()

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = o_proj(attn_out)
        hidden_states = residual + attn_out

        # --- MLP (SwiGLU) ---
        residual = hidden_states
        h = ffn_norm(hidden_states)
        h = down_proj(act_fn(gate_proj(h)) * up_proj(h))
        hidden_states = residual + h

        return hidden_states

    return torch.compile(block_forward, dynamic=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def prepare_for_spyre(model: Any) -> None:
    """Apply Spyre adaptations to a Pixtral vision tower in-place.

    Builds the CPU patch-embed closure and compiled pre-LN encoder blocks,
    and stashes the axial frequencies for per-image CPU cos/sin construction.
    """
    tower = _get_pixtral_tower(model)
    cfg = tower.config

    num_heads = cfg.num_attention_heads
    orig_head_dim = cfg.hidden_size // num_heads  # typically 64
    scale = orig_head_dim**-0.5

    layers = tower.transformer.layers

    # Stock rotate_half avoids the interleaved reshape from #3138.
    head_dim = orig_head_dim

    # Snapshot the CPU patch-embed closure (Conv2d + ln_pre; keeps working on
    # CPU after the device move relocates the tower's params).
    model._spyre_pixtral_patch_embed = _make_patch_embed_fn(tower)

    # Snapshot the axial RoPE frequencies on CPU — used in prefill_vision_tower
    # to build per-image cos/sin without a forward through the RoPE module.
    inv_freq: torch.Tensor = tower.rotary_emb.inv_freq.detach().cpu()
    model._spyre_pixtral_inv_freq = inv_freq
    model._spyre_pixtral_patch_size = cfg.patch_size

    # Compile encoder blocks.
    model._spyre_compiled_blocks = [
        _make_compiled_pixtral_block(layer, num_heads, head_dim, scale)
        for layer in layers
    ]


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype = torch.float16,
    trust_remote_code: bool | None = None,
) -> PixtralVisionModel:
    """Load the bare PixtralVisionModel (stock HF, for tests).

    Pulls just the vision tower out of the multimodal checkpoint by remapping
    ``model.vision_tower.*`` keys into a fresh ``PixtralVisionModel`` — no
    ``trust_remote_code`` and without materializing the full VLM.
    """
    import json
    from collections import defaultdict

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from hf_adapters._model_loading import load_model_config

    cfg: PretrainedConfig = load_model_config(model_path, subfolder="")
    tower = PixtralVisionModel(cfg.vision_config)

    idx_path: str = hf_hub_download(
        os.fspath(model_path), "model.safetensors.index.json"
    )
    with open(idx_path) as f:
        idx: dict[str, dict[str, str]] = json.load(f)

    # Mistral3ForConditionalGeneration stores vision weights at "model.vision_tower.*"
    prefix = "model.vision_tower."
    shard_keys: dict[str, dict[str, str]] = defaultdict(dict)
    for k, shard in idx["weight_map"].items():
        if k.startswith(prefix):
            shard_keys[shard][k[len(prefix) :]] = k

    state: dict[str, torch.Tensor] = {}
    for shard, key_map in shard_keys.items():
        data: dict[str, torch.Tensor] = load_file(
            hf_hub_download(os.fspath(model_path), shard)
        )
        for new_key, old_key in key_map.items():
            state[new_key] = data[old_key]

    missing, unexpected = tower.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected pixtral-tower keys: {unexpected[:5]}"
    torch.nn.Module.to(tower, dtype=dtype)
    tower.eval()
    tower.requires_grad_(False)
    return tower


def load_model(model_path, dtype=torch.float16):
    """Load a Pixtral vision tower and prepare it for Spyre."""
    model = load_hf_model(model_path, dtype)
    prepare_for_spyre(model)
    print("Moving Pixtral vision tower to Spyre ...")
    torch.nn.Module.to(model, DEVICE)
    disable_weight_tying(model)
    print("Pixtral vision tower ready.")
    return model


def prefill_vision_tower(
    model: Any,
    pixel_values: torch.Tensor,
    image_sizes: list[tuple[int, int]] | torch.Tensor,
    output_hidden_states: bool | int | list[int] | None = False,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]:
    """Run the prepared Pixtral tower: pixel_values → last_hidden_state.

    Args:
        model: The multimodal model (or bare tower) prepared by ``prepare_for_spyre``.
        pixel_values: ``[B, 3, H, W]`` fp16 tensor on CPU.
        image_sizes: list of ``(H, W)`` tuples, one per image.
        output_hidden_states: True captures all states; an integer or list selects
            HF hidden-state indices, retaining None placeholders for other layers.

    Returns:
        ``last_hidden_state`` ``[1, total_patches, hidden]`` on Spyre (or
        ``(last_hidden_state, tuple_of_per_layer_states)`` when
        hidden states are requested).
    """
    inv_freq: torch.Tensor = model._spyre_pixtral_inv_freq
    patch_embed_fn: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor] = (
        model._spyre_pixtral_patch_embed
    )
    compiled_blocks: list[
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    ] = model._spyre_compiled_blocks
    indices = selected_hidden_states(output_hidden_states)
    selected = (
        resolve_hidden_states_indices(
            _get_pixtral_tower(model),
            indices,
            num_hidden_states=len(compiled_blocks) + 1,
        )
        if indices is not None
        else None
    )

    # Step 1: CPU — patch embed each image and collect per-image patch counts
    # and 2D RoPE position ids.
    all_embeds: list[torch.Tensor] = []
    patch_counts: list[int] = []
    all_cos: list[torch.Tensor] = []
    all_sin: list[torch.Tensor] = []

    patch_size: int = model._spyre_pixtral_patch_size

    for pv, isize in zip(pixel_values, image_sizes):
        height, width = (int(dim) for dim in isize)
        pv_single = pv.unsqueeze(0)  # [1, C, H, W]
        emb = patch_embed_fn(pv_single, (height, width))  # [1, P, hidden]
        all_embeds.append(emb.squeeze(0))  # [P, hidden]
        h_patches = height // patch_size
        w_patches = width // patch_size
        patch_counts.append(h_patches * w_patches)

        # Build correct 2D mesh-grid position IDs for this image
        position_ids = _pixtral_position_ids(h_patches, w_patches)

        # Build stock 2D RoPE cos/sin for this image's patches [P, D].
        dtype = emb.dtype
        cos, sin = _build_pixtral_rope_cos_sin(inv_freq, position_ids, dtype)
        all_cos.append(cos)
        all_sin.append(sin)

    # Concatenate all images into a single sequence [1, total_patches, hidden]
    hidden = torch.cat(all_embeds, dim=0).unsqueeze(0)  # [1, total_patches, hidden]
    total_patches = hidden.shape[1]

    # Concatenate per-image cos/sin [1, total_patches, D].
    cos_all = torch.cat(all_cos, dim=0).unsqueeze(0)
    sin_all = torch.cat(all_sin, dim=0).unsqueeze(0)

    # Right-pad the patch sequence to a Spyre stick (BLOCK_SIZE) multiple.
    # The attention score matmul q@kᵀ is [P, P]; when P is NOT a multiple of
    # BLOCK_SIZE (e.g. 3500 = 54.7 sticks) the wide matmul lowers WRONG on Spyre
    # (cos ~0.74 vs CPU — a ragged final stick in the tiled contraction). Padding
    # P to a stick multiple makes it bit-faithful (cos ~1.0). The pad KEYS are
    # masked (see _build_block_attn_mask) so real queries ignore them; the pad
    # ROWS compute garbage and are cropped off below — identical to the verified
    # BERT encoder path (hf_common.prefill_encoder).
    padded_total = math.ceil(total_patches / BLOCK_SIZE) * BLOCK_SIZE
    pad = padded_total - total_patches
    if pad > 0:
        hidden = F.pad(hidden, (0, 0, 0, pad))  # pad the patch dim with zeros
        cos_all = F.pad(cos_all, (0, 0, 0, pad), value=1.0)
        sin_all = F.pad(sin_all, (0, 0, 0, pad))

    # Build the block-diagonal attention mask on CPU [1, 1, padded, padded]
    attn_mask = _build_block_attn_mask(
        patch_counts, padded_total=padded_total, dtype=hidden.dtype
    )

    # Move inputs to Spyre
    hidden = hidden.to(DEVICE)
    attn_mask = attn_mask.to(DEVICE)
    cos_all = cos_all.to(DEVICE)
    sin_all = sin_all.to(DEVICE)

    # Step 2: Spyre — run compiled blocks
    all_hidden_states: tuple[torch.Tensor | None, ...] = (
        (hidden if selected is None or 0 in selected else None,)
        if output_hidden_states
        else ()
    )
    for index, compiled_block in enumerate(compiled_blocks, start=1):
        hidden = compiled_block(hidden, cos_all, sin_all, attn_mask)
        if output_hidden_states:
            all_hidden_states += (
                hidden if selected is None or index in selected else None,
            )

    # Crop the stick-padding back off so downstream sees exactly total_patches.
    if pad > 0:
        hidden = hidden[:, :total_patches, :]
        if output_hidden_states:
            all_hidden_states = tuple(
                hs[:, :total_patches, :] if hs is not None else None
                for hs in all_hidden_states
            )

    if output_hidden_states:
        return hidden, all_hidden_states
    return hidden
