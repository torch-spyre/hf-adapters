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

"""MetaCLIP 2 (``model_type="metaclip_2"``) text/vision encoders on Spyre.

MetaCLIP 2 is CLIP's architecture: Transformers generates its modeling file
from CLIP's (``modular_metaclip_2.py``), keeping the pre-LN encoder layout,
quick-GELU/GELU MLPs, causal text attention, CLS vision pooling, and bias-free
projections. Its classes do not subclass CLIP's, so this module reuses
``hf_clip``'s preparation with the MetaCLIP 2 class family. The only
behavioral difference, text pooling at the first ``eos_token_id`` without
CLIP's legacy ``eos_token_id == 2`` argmax fallback, stays in the stock HF
forward. Released checkpoints use a 901,629-token worldwide vocabulary (or
mT5's 250K); the token embedding stays on CPU with the other embeddings.
"""

from __future__ import annotations

from transformers import (
    MetaClip2Model,
    MetaClip2TextConfig,
    MetaClip2TextModel,
    MetaClip2TextModelWithProjection,
    MetaClip2VisionConfig,
    MetaClip2VisionModel,
    MetaClip2VisionModelWithProjection,
)
from transformers.modeling_utils import PreTrainedModel

from hf_adapters.hf_clip import (
    SPYRE_DIMENSION_CONFIGS,
    SPYRE_PADDED_DIMENSIONS,
    ClipFamily,
    _is_encoder_only,
    _run_backbone_forward,
    prepare_clip_family,
)

__all__: list[str] = [
    "SPYRE_DIMENSION_CONFIGS",
    "SPYRE_PADDED_DIMENSIONS",
    "METACLIP2_FAMILY",
    "_is_encoder_only",
    "_run_backbone_forward",
    "prepare_for_spyre",
]

METACLIP2_FAMILY: ClipFamily = ClipFamily(
    name="MetaCLIP 2",
    model=MetaClip2Model,
    text_model=MetaClip2TextModel,
    text_model_with_projection=MetaClip2TextModelWithProjection,
    vision_model=MetaClip2VisionModel,
    vision_model_with_projection=MetaClip2VisionModelWithProjection,
    text_config=MetaClip2TextConfig,
    vision_config=MetaClip2VisionConfig,
)


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Prepare full, projected, or bare MetaCLIP 2 towers, keeping HF pooling."""
    prepare_clip_family(model, METACLIP2_FAMILY)
