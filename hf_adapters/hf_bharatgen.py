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
HuggingFace Transformers adapter for BharatGen Param models on Spyre.

Covers ``model_type`` ``parambharatgen`` (architecture
``ParamBharatGenForCausalLM``), e.g. ``bharatgenai/Param-1-5B``.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    # Pass trust_remote_code=True for BharatGen Model to be loaded.
    model = AutoSpyreModelForCausalLM.from_pretrained("bharatgenai/Param-1-5B", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("bharatgenai/Param-1-5B")
    encoded = tokenizer(["Hello!"], return_tensors="pt", padding=True)
    sequences = model.generate(**encoded, max_new_tokens=32)
    print(tokenizer.batch_decode(sequences[:, encoded["input_ids"].shape[1] :]))
"""

import os

import torch
from transformers import LlamaConfig, PretrainedConfig, PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hf_adapters.hf_common import (
    prepare_standard_gqa,
    standard_gqa_backbone_forward,
    standard_gqa_forward,
)

_run_forward = standard_gqa_forward
_run_backbone_forward = standard_gqa_backbone_forward


def load_hf_model(
    model_path: str | os.PathLike[str],
    dtype: torch.dtype = torch.float16,
    trust_remote_code: bool | None = None,
) -> PreTrainedModel:
    """Load a BharatGen Param checkpoint as a native ``ParamBharatGenForCausalLM``.

    Param ships custom modeling code, so the caller must opt in with
    ``trust_remote_code=True`` (threaded from ``AutoSpyreModelForCausalLM.from_pretrained``
    through ``hf_common.load_model_common``); loading without it raises the same
    "requires custom code" error stock HF would. This loader also defuses the
    repo's buggy ``rope_scaling`` config default before instantiation.
    """
    from transformers import AutoModelForCausalLM

    from hf_adapters._model_loading import load_model_config

    param_config: PretrainedConfig = load_model_config(
        model_path, subfolder="", trust_remote_code=trust_remote_code
    )
    # config_parambharatgen defaults rope_scaling to a dict whose keys the
    # modeling code's _init_rope mis-reads (config key ``rope_type`` vs modeling
    # key ``type``) -> KeyError at construction. This checkpoint applies no
    # scaling (rope_theta only), so clear it and take the unscaled RoPE branch.
    param_config.rope_scaling = None

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=param_config,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
        use_kernels=False,
    )
    # Param's non-persistent rotary buffers are not restored by the current HF
    # loader. Reconstruct them before any stock-HF reference forward, using
    # Param's own initializer to rebuild inv_freq and both cos/sin caches in FP32.
    for layer in model.model.layers:
        rope = layer.self_attn.rotary_emb
        layer.self_attn.rotary_emb = type(rope)(
            rope.dim,
            max_position_embeddings=rope.max_position_embeddings,
            base=rope.base,
            device="cpu",
        )
    return model


def prepare_for_spyre(model):
    """Use native HF RoPE with Param's standard half-split attention layout.

    Param's legacy rotary API takes seq_len and returns a full cache. Its
    unscaled math is identical to HF Llama's position_ids API, so a fresh Llama
    rotary module also avoids relying on Param's loaded non-persistent buffers.
    """
    from hf_adapters.hf_common import get_backbone

    backbone = get_backbone(model)
    cfg = model.config
    if cfg.rope_scaling is not None:
        raise ValueError("BharatGen adapter supports only unscaled RoPE")
    backbone.rotary_emb = LlamaRotaryEmbedding(
        LlamaConfig(
            hidden_size=cfg.hidden_size,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            max_position_embeddings=cfg.max_position_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
        )
    )
    for layer in backbone.layers:
        attn = layer.self_attn
        if not hasattr(attn, "scaling"):
            attn.scaling = attn.head_dim**-0.5
    prepare_standard_gqa(model)
