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

"""Hugging Face CLIP text/vision encoders on Spyre.

Stock HF forwards retain causal text attention, EOS/CLS pooling, projections,
and similarity logits. Shared helpers compile and execute the encoder blocks;
embeddings, pooling, and projections remain on CPU.

``prepare_clip_family`` is parameterized by the HF class family so that
architecturally identical checkpoints whose Transformers classes do not
subclass CLIP's (MetaCLIP 2, see ``hf_metaclip2``) reuse this preparation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import (
    CLIPModel,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPVisionConfig,
    CLIPVisionModel,
    CLIPVisionModelWithProjection,
)
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel

from hf_adapters.hf_common import (
    encoder_backbone_forward,
    patch_cpu_inputs,
    patch_pre_ln_encoder_forward,
    prepare_pre_ln_encoder,
)

_run_backbone_forward = encoder_backbone_forward
_is_encoder_only = True
SPYRE_DIMENSION_CONFIGS: tuple[str, ...] = ("text_config", "vision_config")
SPYRE_PADDED_DIMENSIONS: tuple[str, ...] = ("intermediate_size",)


@dataclass(frozen=True)
class ClipFamily:
    """The HF classes of one CLIP-layout dual-encoder family."""

    name: str
    model: type[PreTrainedModel]
    text_model: type[PreTrainedModel]
    text_model_with_projection: type[PreTrainedModel]
    vision_model: type[PreTrainedModel]
    vision_model_with_projection: type[PreTrainedModel]
    text_config: type[PretrainedConfig]
    vision_config: type[PretrainedConfig]


CLIP_FAMILY: ClipFamily = ClipFamily(
    name="CLIP",
    model=CLIPModel,
    text_model=CLIPTextModel,
    text_model_with_projection=CLIPTextModelWithProjection,
    vision_model=CLIPVisionModel,
    vision_model_with_projection=CLIPVisionModelWithProjection,
    text_config=CLIPTextConfig,
    vision_config=CLIPVisionConfig,
)


def _tower(model: torch.nn.Module, name: str) -> PreTrainedModel:
    tower: torch.nn.Module = model.get_submodule(name) if name else model
    if not isinstance(tower, PreTrainedModel):
        raise TypeError(f"{name or 'model'} is not a PreTrainedModel")
    return tower


def prepare_clip_family(model: torch.nn.Module, family: ClipFamily) -> None:
    """Prepare full, projected, or bare towers without replacing HF pooling."""
    if getattr(model, "_spyre_clip_prepared", False):
        return
    cpu_submodules: list[str] = []
    prefixes: list[str]
    if isinstance(model, family.model):
        prefixes = ["text_model", "vision_model"]
        cpu_submodules.extend(["text_projection", "visual_projection"])
    elif isinstance(model, family.text_model_with_projection):
        prefixes = ["text_model"]
        cpu_submodules.append("text_projection")
    elif isinstance(model, family.vision_model_with_projection):
        prefixes = ["vision_model"]
        cpu_submodules.append("visual_projection")
    elif isinstance(model, (family.text_model, family.vision_model)):
        prefixes = [""]
    else:
        raise ValueError(
            f"Unsupported {family.name} model architecture: {type(model).__name__}"
        )

    for prefix in prefixes:
        tower: PreTrainedModel = _tower(model, prefix)
        config: PretrainedConfig = tower.config
        if not isinstance(config, (family.text_config, family.vision_config)):
            raise TypeError(
                f"Unsupported {family.name} tower config: {type(config).__name__}"
            )
        encoder: torch.nn.Module = tower.get_submodule("encoder")
        blocks, head_dim = prepare_pre_ln_encoder(encoder, config)
        patch_pre_ln_encoder_forward(encoder, blocks)
        setattr(encoder, "_spyre_head_dim", head_dim)
        if not prefix:
            setattr(model, "_spyre_compiled_blocks", blocks)
        modules: tuple[str, ...]
        if isinstance(tower, family.text_model):
            modules = ("embeddings", "final_layer_norm")
            patch_cpu_inputs(tower, ("input_ids", "attention_mask", "position_ids"))
        else:
            modules = ("embeddings", "pre_layrnorm", "post_layernorm")
            patch_cpu_inputs(tower, ("pixel_values",))
        cpu_submodules.extend(
            f"{prefix}.{name}" if prefix else name for name in modules
        )
    setattr(model, "_spyre_cpu_submodules", cpu_submodules)
    setattr(model, "_spyre_clip_prepared", True)


def prepare_for_spyre(model: torch.nn.Module) -> None:
    """Prepare full, projected, or bare CLIP towers without replacing HF pooling."""
    prepare_clip_family(model, CLIP_FAMILY)
