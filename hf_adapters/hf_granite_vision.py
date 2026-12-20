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
# - rope.rotation_lookup
# End CPU Offloading

"""
HuggingFace Transformers adapter for the text backbone of Granite Vision models.

Loads the stock Granite Vision VLM (no trust_remote_code) and runs *text-only*
causal inference over its Granite text decoder. The SigLIP vision tower and the
projection layers are loaded but unused — for the full image→text pipeline see
``hf_granite_vision_mm``.

The text decoder is architecturally identical to Granite 3.3, so the compiled
block and backbone forward are reused from ``hf_granite``. The only differences
from the bare-Granite causal adapter are checkpoint-shape details that the
shared helpers already handle (``get_backbone`` descends to
``model.model.language_model``; ``text_config`` reads the nested text dims):
this adapter just reads ``logits_scaling`` from the nested ``text_config``.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained(
        "ibm-granite/granite-vision-4.1-4b")
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-vision-4.1-4b")
    encoded = tokenizer(["Hello!"], return_tensors="pt")
    outputs = model.generate(**encoded, max_new_tokens=32)
"""

import os

import torch
from transformers import PreTrainedModel

from hf_adapters import hf_granite
from hf_adapters.hf_common import (
    get_backbone,
    prepare_lm_head_for_spyre,
    prepare_rope_and_heads,
    prepare_standard_gqa_blocks,
    text_config,
)

_run_backbone_forward = hf_granite._run_backbone_forward
_run_forward = hf_granite._run_forward


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype = torch.float16,
    trust_remote_code: bool | None = None,
) -> PreTrainedModel:
    """Load the stock Granite Vision VLM (text-only reference for the harness).

    Returns the ``Granite4VisionForConditionalGeneration`` with the vision tower
    and projectors dropped; its text-only ``forward(input_ids=...)`` (no
    ``pixel_values``) gives the causal-LM reference logits used by the CPU
    accuracy test, and the dropped modules aren't dragged onto Spyre by the
    layout move in ``load_model``.
    """
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
        use_kernels=False,
    )
    # Drop the SigLIP vision tower and the deepstack/spatial projectors — text-only
    # inference (the full image→text pipeline lives in hf_granite_vision_mm).
    if hasattr(model, "model"):
        mm = model.model
        for attr in ("vision_tower", "layerwise_projectors", "spatial_projectors"):
            if hasattr(mm, attr):
                delattr(mm, attr)
    return model


def prepare_for_spyre(model):
    """Apply Spyre adaptations to the Granite Vision text decoder in-place.

    Mirrors ``hf_granite.prepare_for_spyre`` against the VLM's nested text
    backbone: the shared RoPE/head prep and LM-head padding descend via
    ``get_backbone``/``text_config`` on their own. The vision tower is left
    untouched — this is the text-only path.
    """
    prepare_rope_and_heads(model)
    logits_scaling = text_config(model.config).logits_scaling
    prepare_lm_head_for_spyre(
        model, logits_processor=lambda logits: logits / logits_scaling
    )
    backbone = get_backbone(model)
    model._spyre_compiled_blocks = prepare_standard_gqa_blocks(backbone.layers, True)
    model._spyre_compiled_norm = torch.compile(backbone.norm, dynamic=False)
