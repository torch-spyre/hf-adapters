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

"""NVIDIA Nemotron 3.5 Decision: bidirectional Ministral3 with marked readouts."""

from torch import nn
from transformers import PreTrainedModel
from transformers.models.ministral3.modeling_ministral3 import Ministral3Model

from hf_adapters.hf_common import (
    SpyreUnsupportedModelError,
    prepare_decision_head_for_spyre,
)
from hf_adapters.hf_mistral3_embed import prepare_bidirectional_text

# NVIDIA's forward builds the question mask and resets positions per question.
_preserve_prepared_forward = True


def prepare_for_spyre(model: PreTrainedModel) -> None:
    """Keep the checkpoint's decision API, including candidate selection on CPU."""
    if getattr(model, "_spyre_ministral3_decision_prepared", False):
        return
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear):
        raise SpyreUnsupportedModelError("Nemotron Decision requires a linear LM head")
    text = model.base_model
    if not isinstance(text, Ministral3Model):
        raise SpyreUnsupportedModelError("Nemotron Decision requires Ministral3Model")
    prepare_bidirectional_text(text)
    prepare_decision_head_for_spyre(head)
    setattr(model, "_spyre_cpu_submodules", ["model.embed_tokens", "model.rotary_emb"])
    setattr(
        model, "_spyre_device_parameter_name", "model.layers.0.self_attn.q_proj.weight"
    )
    setattr(model, "_spyre_ministral3_decision_prepared", True)
