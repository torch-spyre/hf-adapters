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
# - None
# End CPU Offloading

"""
HuggingFace Transformers adapter for SigLIP vision towers on Spyre.

Targets the ``SiglipVisionModel`` extracted from a multimodal checkpoint
(e.g. the vision tower of Granite Vision 4.1 and Gemma 3). A SigLIP tower is
a **pre-LN, bidirectional, no-RoPE, no-KV-cache** transformer encoder over a
fixed-length patch sequence — the same shape as the BERT-family embedders,
but pre-LN and fed by a Conv2d patch embedding instead of a token table.

What this adapter handles (the vision *tower* only):

    pixel_values [B, 3, H, W]
      → Conv2d patch embed + learned position embedding   (Spyre)
      → N pre-LN encoder blocks (SDPA, GELU-tanh MLP)      (Spyre)
      → post-LayerNorm
      → last_hidden_state [B, P, hidden]

The multimodal projector and the merge of image features into the text stream
are a separate concern (VLM integration) and are not handled here.

Spyre adaptations:
- ``head_dim`` (SigLIP: 1152/16 = 72) is below a stick (BLOCK_SIZE=64) for the
  reshape, so Q/K/V/O are zero-padded to the next stick multiple (72 → 128)
  with the SDPA scale held at ``1/sqrt(72)``.
- The Conv2d patch embed and learned position embedding run on the tower's
  device using native torch-spyre operations. Pixel inputs are moved to that
  device and cast to the convolution weight dtype.
Usage::

    from hf_adapters.hf_siglip_vision import load_model, prefill_vision_tower
    model = load_model("ibm-granite/granite-vision-4.1-4b")
    # pixel_values: [B, 3, 384, 384] on CPU
    last_hidden = prefill_vision_tower(model, pixel_values)
"""

import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig, SiglipVisionConfig, SiglipVisionModel

from hf_adapters.hf_common import (
    prefill_vision,
    prepare_pre_ln_encoder,
    vision_backbone_forward,
)

_run_backbone_forward = vision_backbone_forward
_is_vision_tower = True


def _get_vision_tower(model: Any) -> SiglipVisionModel:
    """Return the ``SiglipVisionModel`` regardless of how it was loaded.

    Accepts the bare tower (``SiglipVisionModel`` — has ``encoder`` directly) or
    a multimodal wrapper exposing it at ``model.vision_tower`` /
    ``model.model.vision_tower``.
    """
    if hasattr(model, "encoder") and hasattr(model, "embeddings"):
        if isinstance(model, SiglipVisionModel):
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
        if ok and isinstance(obj, SiglipVisionModel):
            return obj
    raise ValueError(f"Could not locate a SigLIP vision tower on {type(model)}")


def _get_inner(tower: SiglipVisionModel) -> SiglipVisionModel:
    """Resolve the module holding ``embeddings``/``encoder``/``post_layernorm``.

    In transformers 5.x ``SiglipVisionModel`` holds these directly; older
    layouts nest them under ``.vision_model``.
    """
    if hasattr(tower, "encoder") and hasattr(tower, "embeddings"):
        return tower
    inner: SiglipVisionModel = getattr(tower, "vision_model", tower)
    return inner


def _make_patch_embed(
    inner: SiglipVisionModel,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a device callable: pixels [B,C,H,W] -> patches [B,P,hidden].

    Use the tower's live convolution and position table so a device/dtype move
    after preparation also applies to patch embedding. This fixed-resolution
    path retains the original patch order and learned position addition.

    The position *indices* are captured once on CPU as int32: torch-spyre's
    ``load_model_to_spyre`` (the ``nn.Module.to`` override) casts every buffer,
    integer ones included, to the requested model dtype, so the moved
    ``position_ids`` buffer becomes fp16/bf16 and cannot index the table (bf16
    is not exact above 256). The indices are static; the table stays live.
    """
    emb = inner.embeddings
    position_ids: torch.Tensor = emb.position_ids.detach().to("cpu", torch.int32)

    def patch_embed(pixel_values: torch.Tensor) -> torch.Tensor:
        conv: torch.nn.Conv2d = emb.patch_embedding
        weight: torch.Tensor = conv.weight
        pv: torch.Tensor = pixel_values.to(device=weight.device, dtype=weight.dtype)
        # HF uses "valid"; explicit zero padding also works in eager Spyre.
        padding: str | tuple[int, ...] = (
            (0, 0) if conv.padding == "valid" else conv.padding
        )
        patches: torch.Tensor = F.conv2d(
            pv,
            weight,
            conv.bias,
            stride=conv.stride,
            padding=padding,
            dilation=conv.dilation,
            groups=conv.groups,
        )
        patches = patches.flatten(2).transpose(1, 2)  # [B, P, hidden]
        positions: torch.Tensor = emb.position_embedding(
            position_ids.to(device=emb.position_embedding.weight.device)
        )
        return patches + positions

    return patch_embed


def prepare_for_spyre(model: Any) -> None:
    """Pad and compile a vision tower and bind its device patch embedding."""
    tower: SiglipVisionModel = _get_vision_tower(model)
    inner: SiglipVisionModel = _get_inner(tower)
    model._spyre_patch_embed = _make_patch_embed(inner)
    model._spyre_post_layernorm = inner.post_layernorm
    cfg = inner.config
    if not isinstance(cfg, SiglipVisionConfig):
        raise TypeError(f"Expected SiglipVisionConfig, got {type(cfg).__name__}")
    model._spyre_compiled_blocks, model._spyre_head_dim = prepare_pre_ln_encoder(
        inner.encoder, cfg
    )


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype = torch.float16,
    trust_remote_code: bool | None = None,
) -> SiglipVisionModel:
    """Load the bare ``SiglipVisionModel`` reference (stock HF, for tests).

    Pulls just the vision tower out of the multimodal checkpoint by remapping
    ``model.vision_tower.*`` → ``*`` and loading into a fresh
    ``SiglipVisionModel`` — no ``trust_remote_code`` and without materializing
    the full VLM (mirrors ``hf_granite_vision``'s text-backbone extraction).
    """
    import json
    from collections import defaultdict

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from hf_adapters._model_loading import load_model_config

    cfg: PretrainedConfig = load_model_config(model_path, subfolder="")
    tower = SiglipVisionModel(cfg.vision_config)

    idx_path: str = hf_hub_download(
        os.fspath(model_path), "model.safetensors.index.json"
    )
    with open(idx_path) as f:
        idx: dict[str, dict[str, str]] = json.load(f)

    prefix = "model.vision_tower.vision_model."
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
    assert not unexpected, f"unexpected vision-tower keys: {unexpected[:5]}"
    torch.nn.Module.to(tower, dtype=dtype)
    tower.eval()
    tower.requires_grad_(False)
    return tower


def prefill_vision_tower(model, pixel_values, output_hidden_states=False):
    """Run the prepared tower: pixel_values -> last_hidden_state [B, P, hidden].

    With ``output_hidden_states=True`` also returns the per-layer hidden states
    tuple (HF convention), so a VLM can select ``vision_feature_layer``.
    """
    return prefill_vision(
        _run_backbone_forward,
        model,
        pixel_values,
        output_hidden_states=output_hidden_states,
    )
