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
Model registries and programmatic selection for tests.

This module contains:
1. CAUSAL_LM_MODELS and EMBEDDING_MODELS registries (moved from conftest.py)
2. Programmatic selection of representative models based on CONFIG_TO_ADAPTER_MODULE_MAPPING

When new adapters are added to CONFIG_TO_ADAPTER_MODULE_MAPPING, tests will
automatically cover them by selecting one representative model per adapter.
"""

from __future__ import annotations

import os
import platform
import types
from collections.abc import Collection
from pathlib import Path
from typing import Any

# NOTE: no top-level ``import pytest``. The weekly scan's generate-matrix job imports
# this registry (WEEKLY_SCAN_*_PATHS) from an environment without the ``test``
# dependency group; ``xfail_non_blocking`` imports pytest lazily instead.
import yaml


def _include_gated() -> bool:
    """Whether gated models should be included in the parametrized test lists.

    Gated models (Llama, google/gemma-*, some Mistral repos) require HF auth.
    They are excluded by default so runs in environments without auth don't fail
    on collection. Set ``SPYRE_INCLUDE_GATED=1`` (e.g. on the Spyre pod, where the
    HF token is configured) to opt them in.
    """
    return os.getenv("SPYRE_INCLUDE_GATED", "0") == "1"


def _include_trust_remote_code() -> bool:
    """Whether ``trust_remote_code`` models should be included in test lists.

    Some checkpoints (e.g. bharatgenai/Param-1-5B) ship custom modelling code on
    the Hub and only load with ``trust_remote_code=True``. We do not run them
    implicitly in CI so they are excluded by default.
    Set ``SPYRE_INCLUDE_TRUST_REMOTE_CODE=1`` to opt them in.
    """
    return os.getenv("SPYRE_INCLUDE_TRUST_REMOTE_CODE", "0") == "1"


# Model registries - shared by all tests
CAUSAL_LM_MODELS = {
    # hf_gpt2.py
    "gpt2": {
        "name": "GPT-2 124M",
        "path": "gpt2",
        "adapter": "hf_gpt2.py",
        "size": "0.1b",
        "weekly_perf": True,
    },
    # hf_gpt_neo.py
    "gpt_neo": {
        "name": "GPT-Neo 125M",
        "path": "EleutherAI/gpt-neo-125m",
        "adapter": "hf_gpt_neo.py",
        "size": "0.1b",
        "weekly_perf": True,
    },
    # hf_opt.py
    "opt": {
        "name": "OPT 125M",
        "path": "facebook/opt-125m",
        "adapter": "hf_opt.py",
        "size": "0.1b",
        "weekly_perf": True,
    },
    # hf_gpt_neox.py
    "pythia_410m": {
        "name": "Pythia 410M",
        "path": "EleutherAI/pythia-410m",
        "adapter": "hf_gpt_neox.py",
        "size": "0.4b",
        "weekly_perf": True,
    },
    # hf_granite.py
    "granite8b": {
        "name": "Granite 3.3 8B",
        "path": "ibm-granite/granite-3.3-8b-instruct",
        "adapter": "hf_granite.py",
        "size": "8b",
        "multicard_smoke": True,
    },
    "granite2b": {
        "name": "Granite 3.3 2B",
        "path": "ibm-granite/granite-3.3-2b-instruct",
        "adapter": "hf_granite.py",
        "size": "2b",
        "weekly_perf": True,
    },
    # hf_granitemoehybrid.py
    "granite4": {
        "always_test": True,  # Keep the attention-only path alongside the hybrids.
        "name": "Granite 4.0 1B",
        "path": "ibm-granite/granite-4.0-1b-base",
        "adapter": "hf_granitemoehybrid.py",
        "size": "1b",
        "weekly_perf": True,
    },
    "granite4_instruct": {
        "name": "Granite 4.0 1B Instruct",
        "path": "ibm-granite/granite-4.0-1b",
        "adapter": "hf_granitemoehybrid.py",
        "size": "1b",
    },
    "granite4_h_350m": {
        "name": "Granite 4.0 H 350M",
        "path": "ibm-granite/granite-4.0-h-350m",
        "adapter": "hf_granitemoehybrid.py",
        "size": "0.35b",
    },
    "granite4_h_350m_base": {
        "name": "Granite 4.0 H 350M Base",
        "path": "ibm-granite/granite-4.0-h-350m-base",
        "adapter": "hf_granitemoehybrid.py",
        "size": "0.35b",
    },
    "granite4_h_1b": {
        "always_test": True,
        "name": "Granite 4.0 H 1B",
        "path": "ibm-granite/granite-4.0-h-1b",
        "adapter": "hf_granitemoehybrid.py",
        "size": "1b",
    },
    "granite4_h_micro": {
        "name": "Granite 4.0 H Micro",
        "path": "ibm-granite/granite-4.0-h-micro",
        "adapter": "hf_granitemoehybrid.py",
        "size": "3b",
    },
    "granite4_h_micro_base": {
        "name": "Granite 4.0 H Micro Base",
        "path": "ibm-granite/granite-4.0-h-micro-base",
        "adapter": "hf_granitemoehybrid.py",
        "size": "3b",
    },
    "granite4_micro": {
        "name": "Granite 4.0 Micro",
        "path": "ibm-granite/granite-4.0-micro",
        "adapter": "hf_granitemoehybrid.py",
        "size": "3b",
    },
    "granite41_8b": {
        "name": "Granite 4.1 8B",
        "path": "ibm-granite/granite-4.1-8b",
        "adapter": "hf_granitemoehybrid.py",
        "size": "8b",
    },
    # hf_granite_swa.py
    "granite41_20b": {
        "name": "Granite 4.1 20B",
        "path": "ibm-research/granite-4.1-20b",
        "adapter": "hf_granite_swa.py",
        "size": "20b",
        # Not yet publicly accessible on the HF Hub -- drop this once the model ships.
        "is_gated": True,
    },
    # hf_granite_vision.py
    "granite-vision": {
        "name": "Granite Vision 4.1 4B",
        "path": "ibm-granite/granite-vision-4.1-4b",
        "adapter": "hf_granite_vision.py",
        "size": "4b",
        "weekly_perf": False,  # Vision models are unsupported by spyre-perf-suite.
    },
    # hf_smollm3.py
    "smollm3": {
        "name": "SmolLM3 3B",
        "path": "HuggingFaceTB/SmolLM3-3B-Base",
        "adapter": "hf_smollm3.py",
        "size": "3b",
        "weekly_perf": True,
    },
    # hf_lfm2.py
    "lfm2_350m": {
        "name": "LFM2 350M",
        "path": "LiquidAI/LFM2-350M",
        "adapter": "hf_lfm2.py",
        "size": "0.35b",
        "weekly_perf": True,
    },
    # hf_llama.py
    "exaone_3_5_2_4b": {
        "name": "EXAONE 3.5 2.4B Instruct",
        "path": "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct",
        "adapter": "hf_llama.py",
        "size": "2.4b",
        "always_test": True,
    },
    "tiny_llama": {
        "name": "TinyLlama 1.1B",
        "path": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "adapter": "hf_llama.py",
        "size": "1b",
    },
    # FP8 checkpoints, dequantized to bf16 on load (hf_adapters/quantization.py).
    # "reference" is the unquantized sibling for FP8-vs-bf16 comparisons. Sized
    # above tiny_llama so the per-adapter default pick is unchanged.
    "llama3_2_1b_fp8_dynamic": {
        "name": "Llama 3.2 1B Instruct FP8-dynamic (per-channel)",
        "path": "RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic",
        "adapter": "hf_llama.py",
        "size": "1.2b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "unsloth/Llama-3.2-1B-Instruct",
    },
    "llama3_2_1b_fp8": {
        "name": "Llama 3.2 1B Instruct FP8 (per-tensor, static)",
        "path": "RedHatAI/Llama-3.2-1B-Instruct-FP8",
        "adapter": "hf_llama.py",
        "size": "1.2b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "unsloth/Llama-3.2-1B-Instruct",
    },
    "falcon3": {
        "name": "Falcon 3 1B",
        "path": "tiiuae/Falcon3-1B-Base",
        "adapter": "hf_llama.py",
        "size": "1b",
    },
    "deepseek-coder": {
        "name": "DeepSeek-Coder 1.3B",
        "path": "deepseek-ai/deepseek-coder-1.3b-base",
        "adapter": "hf_llama.py",
        "size": "1.3b",
    },
    "yi_6b": {
        "name": "Yi 1.5 6B",
        "path": "01-ai/Yi-1.5-6B",
        "adapter": "hf_llama.py",
        "size": "6b",
    },
    # hf_bharatgen.py
    "param_1_5b": {
        "name": "BharatGen Param-1 5B",
        "path": "bharatgenai/Param-1-5B",
        "adapter": "hf_bharatgen.py",
        "size": "5b",
        "trust_remote_code": True,
    },
    # hf_phi3.py
    "phi4": {
        "name": "Phi-4 mini",
        "path": "microsoft/Phi-4-mini-instruct",
        "adapter": "hf_phi3.py",
        "size": "3.8b",
    },
    "phi3": {
        "name": "Phi-3.5 mini",
        "path": "microsoft/Phi-3.5-mini-instruct",
        "adapter": "hf_phi3.py",
        "size": "3.8b",
        "weekly_perf": True,
    },
    # hf_qwen2.py
    "qwen2": {
        "name": "Qwen2.5 1.5B",
        "path": "Qwen/Qwen2.5-1.5B",
        "adapter": "hf_qwen2.py",
        "size": "1.5b",
        "weekly_perf": True,
    },
    # hf_qwen3.py
    "qwen3": {
        "name": "Qwen3 0.6B",
        "path": "Qwen/Qwen3-0.6B",
        "adapter": "hf_qwen3.py",
        "size": "0.6b",
        "weekly_perf": True,
    },
    "qwen3_fp8": {
        "name": "Qwen3 0.6B FP8 (128x128 blocks)",
        "path": "Qwen/Qwen3-0.6B-FP8",
        "adapter": "hf_qwen3.py",
        "size": "0.6b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "Qwen/Qwen3-0.6B",
    },
    "qwen3_fp8_dynamic": {
        "name": "Qwen3 0.6B FP8-dynamic (per-channel)",
        "path": "RedHatAI/Qwen3-0.6B-FP8-dynamic",
        "adapter": "hf_qwen3.py",
        "size": "0.6b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "Qwen/Qwen3-0.6B",
    },
    # hf_qwen3_5.py
    "qwen3_5_2b": {
        "name": "Qwen3.5 2B",
        "path": "Qwen/Qwen3.5-2B",
        "adapter": "hf_qwen3_5.py",
        "size": "2b",
        "weekly_perf": True,
    },
    "qwen3_8_27b": {
        "name": "Qwen3.8 27B",
        "path": "Qwen/Qwen3.8-27B",
        "adapter": "hf_qwen3_5.py",
        "size": "27b",
    },
    # hf_qwen3_5_moe.py
    "qwen3_6_35b_a3b": {
        "name": "Qwen3.6 35B A3B",
        "path": "Qwen/Qwen3.6-35B-A3B",
        "adapter": "hf_qwen3_5_moe.py",
        "size": "35b",
        "multicard_smoke": True,
        "weekly_perf": True,
    },
    # hf_qwen4_moe.py — performance harness needs tokenizer-compat support.
    "qwen4_35b_a3b": {
        "name": "Qwen4 35B A3B",
        "path": "Qwen/Qwen4-35B-A3B",
        "adapter": "hf_qwen4_moe.py",
        "size": "35b",
        "multicard_smoke": True,
        "weekly_perf": False,
    },
    # hf_mistral.py
    "ministral": {
        "name": "Ministral 3B",
        "path": "ministral/Ministral-3B-Instruct",
        "adapter": "hf_mistral.py",
        "size": "3b",
        "weekly_perf": True,
    },
    # hf_ministral.py
    "ministral8b": {
        "name": "Ministral-8B-Instruct-2410",
        "path": "mistralai/Ministral-8B-Instruct-2410",
        "adapter": "hf_ministral.py",
        "size": "8b",
        "weekly_perf": True,
    },
    # hf_mistral3.py
    "mistral3": {
        "name": "Mistral-Small-3.2-24B-Instruct-2506",
        "path": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "adapter": "hf_mistral3.py",
        "size": "24b",
    },
    "ministral3": {
        "name": "Ministral-3-14B-Instruct-2512",
        "path": "mistralai/Ministral-3-14B-Instruct-2512",
        "adapter": "hf_mistral3.py",
        "size": "14b",
    },
    "ministral3_8b": {
        "name": "Ministral-3-8B-Instruct-2512",
        "path": "mistralai/Ministral-3-8B-Instruct-2512",
        "adapter": "hf_mistral3.py",
        "size": "8b",
        "weekly_perf": True,
    },
    # hf_olmo.py
    "olmo1b": {
        "name": "OLMo 1B",
        "path": "allenai/OLMo-1B-hf",
        "adapter": "hf_olmo.py",
        "size": "1b",
        "weekly_perf": True,
    },
    # hf_olmo2.py
    "olmo2_1b": {
        "name": "OLMo2 1B",
        "path": "allenai/OLMo-2-0425-1B",
        "adapter": "hf_olmo2.py",
        "size": "1b",
        "weekly_perf": True,
    },
    # hf_olmo3.py
    "olmo3_7b": {
        "name": "OLMo 3 7B Instruct",
        "path": "allenai/Olmo-3-7B-Instruct",
        "adapter": "hf_olmo3.py",
        "size": "7b",
        "weekly_perf": True,
    },
    # hf_olmoe.py
    "olmoe_1b_7b": {
        "name": "OLMoE 1B-7B",
        "path": "allenai/OLMoE-1B-7B-0924",
        "adapter": "hf_olmoe.py",
        "size": "7b",
        "weekly_perf": True,
    },
    # FP8 MoE: per-tensor static FP8 (compressed-tensors), one scale per expert
    # projection; routers (mlp.gate) and lm_head stay bf16.
    "olmoe_1b_7b_instruct_fp8": {
        "name": "OLMoE 1B-7B Instruct FP8 (per-tensor, MoE)",
        "path": "nm-testing/OLMoE-1B-7B-0924-Instruct-FP8",
        "adapter": "hf_olmoe.py",
        "size": "7.1b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "allenai/OLMoE-1B-7B-0924-Instruct",
    },
    # hf_gpt_oss.py
    "gpt_oss_20b": {
        "name": "GPT-OSS 20B (MoE)",
        "path": "openai/gpt-oss-20b",
        "adapter": "hf_gpt_oss.py",
        "size": "20b",
        "dtype": "bfloat16",  # MXFP4 checkpoint, dequantized to bf16
        "weekly_perf": True,
    },
    # hf_gemma2.py
    "gemma2_2b_unsloth": {
        "name": "Gemma 2 2B",
        "path": "unsloth/gemma-2-2b-it",
        "adapter": "hf_gemma2.py",
        "size": "2b",
        "weekly_perf": True,
    },
    "gemma2_9b_unsloth": {
        "name": "Gemma 2 9B",
        "path": "unsloth/gemma-2-9b-it",
        "adapter": "hf_gemma2.py",
        "size": "9b",
    },
    # hf_gemma3.py
    "gemma3_unsloth": {
        "name": "Gemma 3 1B",
        "path": "unsloth/gemma-3-1b-it",
        "adapter": "hf_gemma3.py",
        "size": "1b",
        "weekly_perf": True,
    },
    "gemma3_google": {
        "name": "Gemma 3 1B",
        "path": "google/gemma-3-1b-it",
        "adapter": "hf_gemma3.py",
        "is_gated": True,
        "size": "1b",
    },
    # hf_muse_glimmer.py (text backbone)
    "muse_glimmer_30b": {
        "name": "Muse Glimmer 30B (text)",
        "path": "meta-models/Muse-Glimmer-30B",
        "adapter": "hf_muse_glimmer.py",
        "size": "30b",
        "dtype": "bfloat16",
    },
    "muse_glimmer_1_5_30b": {
        "name": "Muse Glimmer 1.5 30B (text)",
        "path": "meta-models/Muse-Glimmer-1.5-30B",
        "adapter": "hf_muse_glimmer.py",
        "size": "30b",
        "dtype": "bfloat16",
    },
    # hf_gemma4
    "gemma4_base": {
        "name": "Gemma 4 12B Base",
        "path": "google/gemma-4-12b",
        "adapter": "hf_gemma4.py",
        "size": "12b",
        "dtype": "bfloat16",
    },
    "gemma4_google": {
        "name": "Gemma 4 12B",
        "path": "google/gemma-4-12B-it",
        "adapter": "hf_gemma4.py",
        "size": "12b",
        "always_test": True,
        "weekly_perf": True,
    },
    "gemma4_31b": {
        "name": "Gemma 4 31B",
        "path": "google/gemma-4-31b",
        "adapter": "hf_gemma4.py",
        "size": "31b",
        "dtype": "bfloat16",
        "is_gated": True,
    },
    "gemma4_31b_it": {
        "name": "Gemma 4 31B Instruct",
        "path": "google/gemma-4-31b-it",
        "adapter": "hf_gemma4.py",
        "size": "31b",
        "dtype": "bfloat16",
        "is_gated": True,
    },
    # hf_gemma4_moe.py
    "gemma4_moe": {
        "name": "Gemma 4 26B-A4B (MoE)",
        "path": "google/gemma-4-26B-A4B-it",
        "adapter": "hf_gemma4_moe.py",
        "size": "26b",
        "dtype": "bfloat16",
        "weekly_perf": True,
    },
    # hf_gemma4.py E variants
    "gemma4_e2b": {
        "name": "Gemma 4 E2B",
        "path": "google/gemma-4-E2B-it",
        "adapter": "hf_gemma4.py",
        "size": "2b",
        # E2B and E4B exercise distinct released E-variant configurations; keep
        # both in the default matrix even though they share one adapter.
        "always_test": True,
        "weekly_perf": True,
    },
    "gemma4_e4b": {
        "name": "Gemma 4 E4B",
        "path": "google/gemma-4-E4B",
        "adapter": "hf_gemma4.py",
        "size": "4b",
        "always_test": True,
        "weekly_perf": True,
    },
    # DSpark speculative-decoding drafters (block proposers). kind="dspark_draft"
    # keeps them out of the generate-based causal-LM harnesses (see CAUSAL_PATHS);
    # tests/spyre/test_dspark_draft_spyre.py exercises the block-propose path.
    # hf_dspark_qwen3.py
    "dspark_qwen3": {
        "name": "DSpark Qwen3 Drafter (block7)",
        "path": "deepseek-ai/dspark_qwen3_4b_block7",
        "adapter": "hf_dspark_qwen3.py",
        "size": "0.6b",
        "kind": "dspark_draft",
    },
    # hf_dspark_gemma4.py
    "dspark_gemma4": {
        "name": "DSpark Gemma 4 Drafter (block7)",
        "path": "deepseek-ai/dspark_gemma4_12b_block7",
        "adapter": "hf_dspark_gemma4.py",
        "size": "1b",
        "kind": "dspark_draft",
    },
    # hf_dspark_granite.py
    "dspark_granite": {
        "name": "DSpark Granite Drafter (block7)",
        "path": "deepseek-ai/dspark_granite_4_1_8b_block7",
        "adapter": "hf_dspark_granite.py",
        "size": "1b",
        "kind": "dspark_draft",
    },
    # XPress speculative-decoding drafter (DFlash backbone + causal refiner),
    # Qwen3-style layers for a Gemma 4 26B-A4B target. Exercised by
    # tests/spyre/test_xpress_draft_spyre.py; vocab weights come from "target".
    # hf_xpress_qwen3.py
    "xpress_gemma4_26b": {
        "name": "XPress Gemma 4 26B-A4B Drafter (b16)",
        "path": "UIUC-SSAIL/gemma4-26b-a4b-XPress-b16",
        "adapter": "hf_xpress_qwen3.py",
        "size": "0.6b",
        "kind": "xpress_draft",
        "target": "google/gemma-4-26B-A4B-it",
    },
    "diffusiongemma_26b": {
        "name": "DiffusionGemma 26B-A4B-it",
        "path": "google/diffusiongemma-26B-A4B-it",
        "adapter": "hf_diffusion_gemma.py",
        "size": "26b",
        "dtype": "bfloat16",
        "kind": "diffusion",  # not AR; uses block-diffusion generate loop
    },
}

EMBEDDING_MODELS = {
    # hf_gemma3.py
    "embeddinggemma": {
        "name": "EmbeddingGemma 300M",
        "path": "google/embeddinggemma-300m",
        "adapter": "hf_gemma3.py",
        "is_gated": True,
        "size": "0.3b",
    },
    "unsloth_embeddinggemma": {
        "name": "Non-gated EmbeddingGemma",
        "path": "unsloth/embeddinggemma-300m",
        "adapter": "hf_gemma3.py",
        "size": "0.270b",
    },
    # hf_qwen3.py
    "qwen3_embed": {
        "name": "Qwen3-Embedding 0.6B",
        "path": "Qwen/Qwen3-Embedding-0.6B",
        "adapter": "hf_qwen3.py",
        "size": "0.6b",
    },
    # hf_qwen2.py
    "qwen2_embed": {
        "name": "Jina-Qwen2-embed-0.5B",
        "path": "jinaai/jina-code-embeddings-0.5b",
        "adapter": "hf_qwen2.py",
        "size": "0.5b",
    },
    # hf_mistral.py
    "e5_mistral": {
        "name": "E5-Mistral-7B",
        "path": "intfloat/e5-mistral-7b-instruct",
        "adapter": "hf_mistral.py",
        "size": "7b",
    },
    "linq_embed_mistral": {
        "name": "Linq-Embed-Mistral",
        "path": "Linq-AI-Research/Linq-Embed-Mistral",
        "adapter": "hf_mistral.py",
        "size": "7b",
    },
    "sfr_embedding_mistral": {
        "name": "SFR-Embedding-Mistral",
        "path": "Salesforce/SFR-Embedding-Mistral",
        "adapter": "hf_mistral.py",
        "size": "7b",
    },
    # hf_bert.py
    "bge_base": {
        "name": "BGE-base-en-v1.5",
        "path": "BAAI/bge-base-en-v1.5",
        "adapter": "hf_bert.py",
        "size": "0.1b",
    },
    "minilm": {
        "name": "all-MiniLM-L6-v2",
        "path": "sentence-transformers/all-MiniLM-L6-v2",
        "adapter": "hf_bert.py",
        "size": "0.02b",
    },
    "distilbert_embed": {
        "name": "DistilBERT ArguAna GPL",
        "path": "GPL/arguana-msmarco-distilbert-gpl",
        "adapter": "hf_distilbert.py",
        "size": "0.066b",
    },
    "albert_paraphrase_small": {
        "name": "Paraphrase ALBERT Small v2",
        "path": "sentence-transformers/paraphrase-albert-small-v2",
        "adapter": "hf_albert.py",
        "size": "0.012b",
    },
    # hf_modernbert.py
    "modernbert": {
        "name": "ModernBERT-embed-base",
        "path": "nomic-ai/modernbert-embed-base",
        "adapter": "hf_modernbert.py",
        "size": "0.1b",
    },
    "gte_modernbert": {
        "name": "GTE-ModernBERT-base",
        "path": "Alibaba-NLP/gte-modernbert-base",
        "adapter": "hf_modernbert.py",
        "size": "0.1b",
    },
    "granite_embed": {
        "name": "Granite-Embedding-97m-multilingual-r2",
        "path": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "adapter": "hf_modernbert.py",
        "size": "0.1b",
    },
    # hf_xlm_roberta.py
    "bge_m3": {
        "name": "BGE-M3",
        "path": "BAAI/bge-m3",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.5b",
    },
    "granite_125m": {
        "name": "Granite-Embedding-125m-English",
        "path": "ibm-granite/granite-embedding-125m-english",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.1b",
    },
    "granite_278m": {
        "name": "Granite-Embedding-278m-Multilingual",
        "path": "ibm-granite/granite-embedding-278m-multilingual",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.2b",
    },
    "granite_30m": {
        "name": "Granite-Embedding-30m-English",
        "path": "ibm-granite/granite-embedding-30m-english",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.03B",
    },
    "granite_107m": {
        "name": "Granite-Embedding-107m-Multilingual",
        "path": "ibm-granite/granite-embedding-107m-multilingual",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.1B",
    },
    "sentence_camembert_base": {
        "name": "sentence-camembert-base",
        "path": "dangvantuan/sentence-camembert-base",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.1b",
    },
    # hf_mpnet.py
    "mpnet": {
        "name": "all-mpnet-base-v2",
        "path": "sentence-transformers/all-mpnet-base-v2",
        "adapter": "hf_mpnet.py",
        "size": "0.1b",
    },
    # hf_gte.py -- NomicBertConfig and GteConfig share the adapter
    "nomic_embed_v1_5": {
        "name": "nomic-embed-text-v1.5",
        "path": "nomic-ai/nomic-embed-text-v1.5",
        "adapter": "hf_gte.py",
        "size": "0.137b",
    },
    "gte_multilingual_base": {
        "name": "gte-multilingual-base",
        "path": "Alibaba-NLP/gte-multilingual-base",
        "adapter": "hf_gte.py",
        "size": "0.3b",
        "always_test": True,
    },
}


TOKEN_CLASSIFICATION_MODELS = {
    "bert_ner": {
        "name": "BERT base NER",
        "path": "dslim/bert-base-NER",
        "adapter": "hf_bert.py",
        "size": "0.1b",
    },
    "roberta_large_ner": {
        "name": "RoBERTa large NER English",
        "path": "Jean-Baptiste/roberta-large-ner-english",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.3b",
    },
}


TIME_SERIES_MODELS = {
    "granite_flowstate_r1": {
        "name": "Granite Time Series FlowState R1",
        "path": "ibm-granite/granite-timeseries-flowstate-r1",
        "adapter": "hf_flowstate.py",
        "size": "0.009b",
    },
    "patchtst_fm_r1": {
        "name": "IBM PatchTST-FM R1",
        "path": "ibm-research/patchtst-fm-r1",
        "adapter": "hf_patchtst_fm.py",
        "size": "0.26b",
    },
}


# CTC speech recognition (AutoSpyreModelForCTC). Audio in, greedy CTC text out.
CTC_MODELS = {
    "parakeet_ctc_0_6b": {
        "name": "Parakeet CTC 0.6B",
        "path": "nvidia/parakeet-ctc-0.6b",
        "adapter": "hf_parakeet.py",
        "size": "0.6b",
    },
    "parakeet_ctc_1_1b": {
        "name": "Parakeet CTC 1.1B",
        "path": "nvidia/parakeet-ctc-1.1b",
        "adapter": "hf_parakeet.py",
        "size": "1.1b",
        "always_test": True,
        # Audio longer than one window: stock attends over the whole clip, the
        # windows do not, and this model's greedy ids are more sensitive to that.
        "min_long_audio_id_agreement": 0.9,
    },
}


# RNN-T and TDT speech recognition (AutoSpyreModelForRNNT / AutoSpyreModelForTDT):
# the same encoder adapter as CTC, with the stock transducer decoding loop on CPU.
# ``head`` picks the task class. Both share hf_parakeet.py, so both are
# ``always_test`` (the representative selection keeps one model per adapter).
TRANSDUCER_MODELS = {
    "parakeet_rnnt_0_6b": {
        "name": "Parakeet RNN-T 0.6B",
        "path": "nvidia/parakeet-rnnt-0.6b",
        "adapter": "hf_parakeet.py",
        "size": "0.6b",
        "head": "rnnt",
        "always_test": True,
    },
    "parakeet_rnnt_1_1b": {
        "name": "Parakeet RNN-T 1.1B",
        "path": "nvidia/parakeet-rnnt-1.1b",
        "adapter": "hf_parakeet.py",
        "size": "1.1b",
        "head": "rnnt",
        "always_test": True,
    },
    "parakeet_tdt_0_6b_v3": {
        "name": "Parakeet TDT 0.6B v3",
        "path": "nvidia/parakeet-tdt-0.6b-v3",
        "adapter": "hf_parakeet.py",
        "size": "0.6b",
        "head": "tdt",
        "always_test": True,
        # On the synthetic test tone TDT's tokens are near ties, and one flipped
        # duration shifts every later step, so a single 16-bit flip costs
        # several token edits.
        "spyre_max_token_edit_ratio": 0.10,
    },
}


QUESTION_ANSWERING_MODELS = {
    "bert_qa": {
        "name": "BERT base cased SQuAD 2",
        "path": "deepset/bert-base-cased-squad2",
        "adapter": "hf_bert.py",
        "size": "0.1b",
    },
    "roberta_qa": {
        "name": "RoBERTa base SQuAD 2",
        "path": "deepset/roberta-base-squad2",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.1b",
    },
    # hf_distilbert.py
    "distilbert_qa_uncased": {
        "name": "DistilBERT base uncased distilled SQuAD",
        "path": "distilbert/distilbert-base-uncased-distilled-squad",
        "adapter": "hf_distilbert.py",
        "size": "0.07b",
    },
    "distilbert_qa_cased": {
        "name": "DistilBERT base cased distilled SQuAD",
        "path": "distilbert/distilbert-base-cased-distilled-squad",
        "adapter": "hf_distilbert.py",
        "size": "0.07b",
    },
}


MASKED_LM_MODELS = {
    "bert_mlm": {
        "name": "BERT base uncased",
        "path": "google-bert/bert-base-uncased",
        "adapter": "hf_bert.py",
        "size": "0.1b",
    },
    "distilbert_mlm": {
        "name": "DistilBERT base uncased",
        "path": "distilbert/distilbert-base-uncased",
        "adapter": "hf_distilbert.py",
        "size": "0.1b",
    },
    "modernbert_mlm": {
        "name": "ModernBERT base",
        "path": "answerdotai/ModernBERT-base",
        "adapter": "hf_modernbert.py",
        "size": "0.1b",
    },
    "mpnet_mlm": {
        "name": "MPNet base",
        "path": "microsoft/mpnet-base",
        "adapter": "hf_mpnet.py",
        "size": "0.1b",
    },
    "roberta_mlm": {
        "name": "RoBERTa base",
        "path": "FacebookAI/roberta-base",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.1b",
    },
    "xlm_roberta_mlm": {
        "name": "XLM-RoBERTa base",
        "path": "FacebookAI/xlm-roberta-base",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.3b",
    },
}


# Structured-decision models emit variable option logits and separate action logits.
STRUCTURED_DECISION_MODELS = {
    "laya": {
        "name": "Laya",
        "path": "convaiinnovations/laya",
        "adapter": "laya_backend.py",
        "size": "0.4b",
    },
    "laya_typed_decisions": {
        "name": "Laya Typed Decisions",
        "path": "convaiinnovations/laya-typed-decisions",
        "adapter": "laya_backend.py",
        "size": "0.4b",
    },
    "laya_multilingual": {
        "name": "Laya Multilingual",
        "path": "convaiinnovations/laya-multilingual",
        "adapter": "laya_backend.py",
        "size": "0.3b",
    },
}


# Transformers decision models (``AutoModelForDecision``), loaded with
# ``AutoSpyreModelForDecision`` and scored through ``model.decide``.
DECISION_MODELS = {
    "d3_nano": {
        "name": "d3 nano",
        "path": "vllm-sr/d3-nano",
        "adapter": "hf_qwen3_5_decision.py",
        "size": "2b",
    },
    # FP8 (compressed-tensors, per-channel weights, dynamic per-token activations)
    # of d3.1-nano. The key sorts after "d3_nano", so the default pick is unchanged;
    # run it with --model-path vllm-sr/d3.1-nano-FP8.
    "d3_nano_v3_1_fp8": {
        "name": "d3.1 nano FP8",
        "path": "vllm-sr/d3.1-nano-FP8",
        "adapter": "hf_qwen3_5_decision.py",
        "size": "2b",
        "dtype": "bfloat16",
        "quant": "fp8",
        "reference": "vllm-sr/d3.1-nano",
    },
}


IMAGE_CLASSIFICATION_MODELS = {
    "resnet_50": {
        "name": "ResNet-50 (image classification)",
        "path": "microsoft/resnet-50",
        "adapter": "hf_resnet.py",
        "size": "0.026b",
    },
}


# Vision models. ``kind="tower"`` adapters are encoder-only; ``kind="vlm"`` adapters
# are full multimodal models with a causal text decoder, RoPE, KV caches, and ``generate``.
VISION_MODELS: dict[str, dict[str, Any]] = {
    "qwen3_5_35b_a3b_vision_mm": {
        "name": "Qwen3.5-35B-A3B (image-to-text)",
        "path": "Qwen/Qwen3.5-35B-A3B",
        "adapter": "hf_qwen3_5_moe_vision_mm.py",
        "kind": "vlm",
        "size": "35b",
    },
    "qwen3_vl_30b_a3b": {
        "name": "Qwen3-VL-30B-A3B-Instruct",
        "path": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "adapter": "hf_qwen3_vl_moe_mm.py",
        "kind": "vlm",
        "size": "30b",
    },
    "qwen3_vl_2b_instruct": {
        "name": "Qwen3-VL 2B Instruct (image-to-text)",
        "path": "Qwen/Qwen3-VL-2B-Instruct",
        "adapter": "hf_qwen3_vl.py",
        "kind": "vlm",
        "size": "2b",
    },
    "qwen2_vl_2b_instruct": {
        "name": "Qwen2-VL 2B Instruct (image-to-text)",
        "path": "Qwen/Qwen2-VL-2B-Instruct",
        "adapter": "hf_qwen2_5_vl.py",
        "kind": "vlm",
        "size": "2b",
    },
    "qwen2_5_vl_3b_instruct": {
        "name": "Qwen2.5-VL 3B Instruct (image-to-text)",
        "path": "Qwen/Qwen2.5-VL-3B-Instruct",
        "adapter": "hf_qwen2_5_vl.py",
        "kind": "vlm",
        "size": "3b",
        "always_test": True,
    },
    "qwen4_35b_a3b_vision_mm": {
        "name": "Qwen4-35B-A3B (image-to-text)",
        "path": "Qwen/Qwen4-35B-A3B",
        "adapter": "hf_qwen4_vision_mm.py",
        "kind": "vlm",
        "size": "35b",
    },
    "qwen3_5_2b_vision_mm": {
        "name": "Qwen3.5-2B (image-to-text)",
        "path": "Qwen/Qwen3.5-2B",
        "adapter": "hf_qwen3_5_vision_mm.py",
        "kind": "vlm",
        "size": "2b",
    },
    # hf_siglip_vision.py — SigLIP vision tower of Granite Vision 4.1
    "granite_vision_siglip": {
        "name": "Granite Vision 4.1 4B (SigLIP tower)",
        "path": "ibm-granite/granite-vision-4.1-4b",
        "adapter": "hf_siglip_vision.py",
        "kind": "tower",  # bare vision tower: pixel_values -> patch hidden states
    },
    # hf_granite_vision_mm.py — combined two-tower (vision + text) forward
    "granite_vision_mm": {
        "name": "Granite Vision 4.1 4B (both towers)",
        "path": "ibm-granite/granite-vision-4.1-4b",
        "adapter": "hf_granite_vision_mm.py",
        "kind": "vlm",  # multimodal: image + text -> generated text
        "size": "4b",
    },
    # hf_pixtral_vision.py — Pixtral vision tower of Mistral3 Vision models
    "mistral3_vision_pixtral": {
        "name": "Mistral-Small-3.1-24B-Instruct-2503 (Pixtral tower)",
        "path": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "adapter": "hf_pixtral_vision.py",
        "kind": "tower",  # bare vision tower: pixel_values -> patch hidden states
    },
    # hf_mistral3_vision_mm.py — combined two-tower (Pixtral + Mistral text) forward
    "mistral3_vision_mm": {
        "name": "Mistral-Small-3.1-24B-Instruct-2503 (both towers)",
        "path": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "adapter": "hf_mistral3_vision_mm.py",
        "kind": "vlm",  # multimodal: image + text -> generated text
        "size": "24b",
    },
    # hf_mistral3_vision_mm.py — Ministral-3 14B (ministral3 text backbone variant)
    "ministral3_vision_mm": {
        "name": "Ministral-3-14B-Instruct-2512 (both towers)",
        "path": "mistralai/Ministral-3-14B-Instruct-2512",
        "adapter": "hf_mistral3_vision_mm.py",
        "kind": "vlm",  # multimodal: image + text -> generated text
        "dtype": "bfloat16",  # blocked-FP8 checkpoint, dequantized to bf16
        "size": "14b",
    },
    # hf_mistral3_vision_mm.py — Ministral-3 3B (smallest ministral3 vision variant)
    "ministral3_3b_vision_mm": {
        "name": "Ministral-3-3B-Instruct-2512 (both towers)",
        "path": "mistralai/Ministral-3-3B-Instruct-2512",
        "adapter": "hf_mistral3_vision_mm.py",
        "kind": "vlm",  # multimodal: image + text -> generated text
        "dtype": "bfloat16",  # blocked-FP8 checkpoint, dequantized to bf16
        "size": "3b",
    },
    # hf_gemma4_vision.py — Vision tower of encoder-based Gemma4 models
    "gemma4_vision_tower": {
        "name": "Gemma 4 26B-A4B (Vision tower)",
        "path": "google/gemma-4-26B-A4B-it",
        "adapter": "hf_gemma4_vision.py",
        "kind": "tower",
    },
    # hf_gemma4_mm.py — unified encoder-free VLM (image + text -> text)
    "gemma4_mm": {
        "name": "Gemma 4 12B IT (unified VLM)",
        "path": "google/gemma-4-12B-it",
        "adapter": "hf_gemma4_mm.py",
        "kind": "vlm",  # multimodal: image + text -> generated text
        "size": "12b",
        "always_test": True,
    },
    "gemma4_e2b_mm": {
        "name": "Gemma 4 E2B (VLM with PLE)",
        "path": "google/gemma-4-E2B-it",
        "adapter": "hf_gemma4_mm.py",
        "kind": "vlm",
        "size": "2b",
        "always_test": True,
    },
    "gemma4_moe_mm": {
        "name": "Gemma 4 26B-A4B (MoE VLM)",
        "path": "google/gemma-4-26B-A4B-it",
        "adapter": "hf_gemma4_mm.py",
        "kind": "vlm",
        "size": "26b",
        "always_test": True,
    },
    # hf_muse_glimmer_mm.py — Muse vision tower + shared Muse text decoder
    "muse_glimmer_mm": {
        "name": "Muse Glimmer 30B (both towers)",
        "path": "meta-models/Muse-Glimmer-30B",
        "adapter": "hf_muse_glimmer_mm.py",
        "kind": "vlm",
        "dtype": "bfloat16",
        "size": "30b",
    },
    "muse_glimmer_1_5_mm": {
        "name": "Muse Glimmer 1.5 30B (both towers)",
        "path": "meta-models/Muse-Glimmer-1.5-30B",
        "adapter": "hf_muse_glimmer_mm.py",
        "kind": "vlm",
        "dtype": "bfloat16",
        "size": "30b",
    },
}


MULTIMODAL_EMBEDDING_MODELS: dict[str, dict[str, Any]] = {
    "nemotron_3_5_embed_1b": {
        "name": "Nemotron 3.5 Embed 1B BF16",
        "path": "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "adapter": "hf_mistral3_embed.py",
        "kind": "multimodal_embedding",
        "size": "1.55b",
    },
    "qwen3_vl_embedding_2b": {
        "name": "Qwen3-VL-Embedding-2B",
        "path": "Qwen/Qwen3-VL-Embedding-2B",
        "adapter": "hf_qwen3_vl_embedding.py",
        "kind": "multimodal_embedding",
        "size": "2b",
    },
    "embeddinggemma2": {
        "name": "EmbeddingGemma 2",
        "path": "google/embeddinggemma-2",
        "adapter": "hf_embeddinggemma2.py",
        "kind": "multimodal_embedding",
        "size": "0.74b",
    },
    "clip_vit_b_32": {
        "name": "clip-ViT-B-32",
        "path": "sentence-transformers/clip-ViT-B-32",
        "adapter": "hf_clip.py",
        "kind": "multimodal_embedding",
        "size": "0.15b",
    },
    "siglip2_giant_opt_patch16_384": {
        "name": "SigLIP2 giant-opt patch16 384",
        "path": "google/siglip2-giant-opt-patch16-384",
        "adapter": "hf_siglip.py",
        "kind": "multimodal_embedding",
        "size": "1.8b",
    },
}


def _get_adapter_module_name(adapter_module: types.ModuleType) -> str:
    """Extract module name from adapter module object (e.g., hf_qwen3)."""
    return adapter_module.__name__.split(".")[-1]


def _parse_size(size_str: str) -> float:
    """
    Parse size string (e.g., '2b', '0.3B', '1.5b') to float for comparison.

    Args:
        size_str: Size string with 'b' or 'B' suffix (case-insensitive)

    Returns:
        float: Size in billions
    """
    # Remove 'b' or 'B' suffix and convert to float
    return float(size_str.lower().rstrip("b"))


def _select_representative_paths(
    models: dict[str, dict],
    *,
    include_gated: bool,
    include_trust_remote_code: bool | None = None,
    predicate=None,
) -> list[str]:
    """Select representative model paths for each adapter module.

    Groups ``models`` by adapter and picks the smallest (by ``size``) model in
    each group, breaking ties by key name for determinism. Entries marked
    ``always_test`` are included in addition to that representative. Gated
    models are skipped unless ``include_gated``; ``trust_remote_code`` models are
    skipped unless ``include_trust_remote_code``. An optional
    ``predicate(info) -> bool`` filters which entries are eligible (e.g.
    ``kind == "vlm"`` for vision).
    """
    if include_trust_remote_code is None:
        include_trust_remote_code = _include_trust_remote_code()
    adapter_to_keys: dict[str, list[str]] = {}
    for key, info in models.items():
        if info.get("is_gated", False) and not include_gated:
            continue
        if info.get("trust_remote_code", False) and not include_trust_remote_code:
            continue
        if predicate is not None and not predicate(info):
            continue
        adapter = info["adapter"].replace(".py", "")
        adapter_to_keys.setdefault(adapter, []).append(key)

    paths: list[str] = []
    for keys in adapter_to_keys.values():
        # Prefer smaller models (by size field) for faster tests; tie-break on
        # key name for consistency across runs.
        sorted_keys = sorted(
            keys,
            key=lambda k: (_parse_size(models[k]["size"]), k),
        )
        selected_keys = {sorted_keys[0]}
        selected_keys.update(
            key for key in sorted_keys if models[key].get("always_test", False)
        )
        paths.extend(models[key]["path"] for key in sorted_keys if key in selected_keys)
    return paths


_INTEGRATION_CONFIG = Path(__file__).parent / "model_lists" / "integration.yaml"


def integration_models(requested: Collection[str] = ()) -> dict[str, list[str]]:
    """Honor configured suites. For off-list paths, prefer text and fall back to VLM."""
    models: dict[str, list[str]] = yaml.safe_load(_INTEGRATION_CONFIG.read_text())
    if not requested:
        # Validate against all eligible checkpoints before the matrix applies
        # architecture-specific skips (e.g. Qwen on ppc64le).
        for suite, eligible in (
            ("token_compare", GLOBAL_ALL_CAUSAL_PATHS),
            ("vlm", GLOBAL_ALL_VISION_PATHS),
        ):
            unavailable = sorted(set(models[suite]) - set(eligible))
            if unavailable:
                raise ValueError(
                    f"{_INTEGRATION_CONFIG}: {suite} has unavailable model paths "
                    f"(unregistered, excluded, or registered for another suite): "
                    f"{', '.join(unavailable)}"
                )
        return models

    text, vision = models["token_compare"], models["vlm"]
    routed: dict[str, list[str]] = {"token_compare": [], "vlm": []}
    for path in requested:
        if path in text or path in vision:
            if path in text:
                routed["token_compare"].append(path)
            if path in vision:
                routed["vlm"].append(path)
        elif path in GLOBAL_ALL_CAUSAL_PATHS:
            routed["token_compare"].append(path)
        elif path in GLOBAL_ALL_VISION_PATHS:
            routed["vlm"].append(path)
    return routed


def _load_excluded_paths(arch_specific: bool = True) -> frozenset[str]:
    """Load excluded model paths from tests/model_lists/exclude.yaml.

    Always loads the ``models:`` section.  On ppc64le also loads the
    ``ppc64le_models:`` section so Qwen (and any future ppc64le-only exclusions)
    are never downloaded or run on that architecture.  Pass
    ``arch_specific=False`` to load only the architecture-independent list.
    """
    exclude_file = os.path.join(
        os.path.dirname(__file__), "model_lists", "exclude.yaml"
    )
    if not os.path.isfile(exclude_file):
        return frozenset()

    with open(exclude_file, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{exclude_file} did not parse to a mapping")

    allowed_sections = {"models", "ppc64le_models"}
    unexpected = set(data.keys()) - allowed_sections
    if unexpected:
        raise ValueError(
            f"{exclude_file} contains unexpected section(s): {sorted(unexpected)}; "
            f"allowed: {sorted(allowed_sections)}"
        )

    for key, val in data.items():
        if not (isinstance(val, list) and all(isinstance(x, str) for x in val)):
            raise ValueError(
                f"{exclude_file} '{key}' section must be a list of strings (got {type(val).__name__})"
            )

    excluded: set[str] = set(data.get("models") or [])
    if arch_specific and platform.machine() == "ppc64le":
        excluded |= set(data.get("ppc64le_models") or [])
    return frozenset(excluded)


_EXCLUDED_PATHS = _load_excluded_paths()
_GLOBAL_EXCLUDED_PATHS = _load_excluded_paths(arch_specific=False)


def _exclude(paths: list[str], arch_specific: bool = True) -> list[str]:
    """Drop any path listed in tests/model_lists/exclude.yaml."""
    excluded = _EXCLUDED_PATHS if arch_specific else _GLOBAL_EXCLUDED_PATHS
    return [p for p in paths if p not in excluded]


# At least one representative model per adapter module (smallest by size), plus
# any explicitly ``always_test`` configurations, so tests automatically cover
# new adapters and materially distinct configurations. A single
# ``_include_gated()`` snapshot is shared across all selections.
# ``kind == "vlm"`` excludes bare vision towers.
_include_gated_flag = _include_gated()


# ``DRAFTER_KINDS`` entries are speculative-decoding drafters (block proposers,
# driven by ``_run_draft_block`` / ``propose_block`` — no ``generate``), so they
# are registered for adapter-coverage but excluded from the generate-based
# CPU/Spyre causal-LM harnesses; they are exercised by
# tests/spyre/test_dspark_draft_spyre.py and tests/spyre/test_xpress_draft_spyre.py.
DRAFTER_KINDS = ("dspark_draft", "xpress_draft")
# ``kind == "diffusion"`` entries (e.g. DiffusionGemma) use a block-diffusion
# generate loop that is incompatible with the AR causal-LM harness; they are
# exercised by tests/spyre/test_diffusion_gemma.py.
CAUSAL_PATHS: list[str] = _exclude(
    _select_representative_paths(
        CAUSAL_LM_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") not in (*DRAFTER_KINDS, "diffusion"),
    )
)

WEEKLY_PERF_PATHS: list[str] = _exclude(
    [
        info["path"]
        for info in CAUSAL_LM_MODELS.values()
        if info.get("weekly_perf", False)
    ],
    arch_specific=False,
)

MULTICARD_SMOKE_PATHS: list[str] = _exclude(
    [
        info["path"]
        for info in CAUSAL_LM_MODELS.values()
        if info.get("multicard_smoke", False)
        and (_include_gated_flag or not info.get("is_gated", False))
    ]
)
# The DSpark drafter checkpoints (block proposers), one per adapter — exercised by
# tests/spyre/test_dspark_draft_spyre.py via the block-propose ``_run_draft_block``.
DSPARK_PATHS: list[str] = _exclude(
    _select_representative_paths(
        CAUSAL_LM_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") == "dspark_draft",
    )
)
# The XPress drafter checkpoints — exercised by tests/spyre/test_xpress_draft_spyre.py.
XPRESS_PATHS: list[str] = _exclude(
    _select_representative_paths(
        CAUSAL_LM_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") == "xpress_draft",
    )
)
EMBED_PATHS: list[str] = _exclude(
    _select_representative_paths(EMBEDDING_MODELS, include_gated=_include_gated_flag)
)
MULTIMODAL_EMBED_PATHS: list[str] = _exclude(
    _select_representative_paths(
        MULTIMODAL_EMBEDDING_MODELS,
        include_gated=_include_gated_flag,
    )
)
MASKED_LM_PATHS: list[str] = _exclude(
    _select_representative_paths(MASKED_LM_MODELS, include_gated=_include_gated_flag)
)
QUESTION_ANSWERING_PATHS: list[str] = _exclude(
    _select_representative_paths(
        QUESTION_ANSWERING_MODELS, include_gated=_include_gated_flag
    )
)
TOKEN_CLASSIFICATION_PATHS: list[str] = _exclude(
    _select_representative_paths(
        TOKEN_CLASSIFICATION_MODELS, include_gated=_include_gated_flag
    )
)
TIME_SERIES_PATHS: list[str] = _exclude(
    _select_representative_paths(TIME_SERIES_MODELS, include_gated=_include_gated_flag)
)
CTC_PATHS: list[str] = _exclude(
    _select_representative_paths(CTC_MODELS, include_gated=_include_gated_flag)
)
TRANSDUCER_PATHS: list[str] = _exclude(
    _select_representative_paths(TRANSDUCER_MODELS, include_gated=_include_gated_flag)
)
STRUCTURED_DECISION_PATHS: list[str] = _exclude(
    _select_representative_paths(
        STRUCTURED_DECISION_MODELS, include_gated=_include_gated_flag
    )
)
DECISION_PATHS: list[str] = _exclude(
    _select_representative_paths(DECISION_MODELS, include_gated=_include_gated_flag)
)
VISION_PATHS: list[str] = _exclude(
    _select_representative_paths(
        VISION_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") == "vlm",
    )
)
IMAGE_CLASSIFICATION_PATHS: list[str] = _exclude(
    _select_representative_paths(
        IMAGE_CLASSIFICATION_MODELS, include_gated=_include_gated_flag
    )
)


def _all_paths(
    models: dict[str, dict],
    *,
    include_gated: bool,
    include_trust_remote_code: bool | None = None,
    predicate=None,
) -> list[str]:
    """All registered paths (no per-adapter reduction), for explicit selection.

    Unlike ``_select_representative_paths``, this keeps every model in ``models``
    -- used to let an explicit ``--only`` allowlist (see generate_test_matrix.py)
    target a non-representative checkpoint, e.g. a larger model that shares an
    adapter with a smaller default.
    """
    if include_trust_remote_code is None:
        include_trust_remote_code = _include_trust_remote_code()
    return [
        info["path"]
        for info in models.values()
        if (include_gated or not info.get("is_gated", False))
        and (include_trust_remote_code or not info.get("trust_remote_code", False))
        and (predicate is None or predicate(info))
    ]


# Paths that must be loaded with ``trust_remote_code=True``
# Spans all category registries so a single lookup covers any harness. Test
# call sites check membership in ``REMOTE_CODE_PATHS`` to decide whether to
# forward ``trust_remote_code=True`` to ``from_pretrained``.
REMOTE_CODE_PATHS: frozenset[str] = frozenset(
    info["path"]
    for models in (
        CAUSAL_LM_MODELS,
        EMBEDDING_MODELS,
        MASKED_LM_MODELS,
        QUESTION_ANSWERING_MODELS,
        TOKEN_CLASSIFICATION_MODELS,
        TIME_SERIES_MODELS,
        CTC_MODELS,
        TRANSDUCER_MODELS,
        STRUCTURED_DECISION_MODELS,
        DECISION_MODELS,
        IMAGE_CLASSIFICATION_MODELS,
        VISION_MODELS,
        MULTIMODAL_EMBEDDING_MODELS,
    )
    for info in models.values()
    if info.get("trust_remote_code", False)
)


# Every registered path per category, bypassing the smallest-per-adapter
# reduction above -- used by generate_test_matrix.py's ``--only`` allowlist so
# a caller can target any registered checkpoint, not just the adapter's
# default representative. _exclude() applies here too, so --only can't override it.
ALL_CAUSAL_PATHS: list[str] = _exclude(
    _all_paths(
        CAUSAL_LM_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") not in (*DRAFTER_KINDS, "diffusion"),
    )
)
GLOBAL_ALL_CAUSAL_PATHS: list[str] = _exclude(
    _all_paths(
        CAUSAL_LM_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") not in (*DRAFTER_KINDS, "diffusion"),
    ),
    arch_specific=False,
)
ALL_MULTIMODAL_EMBED_PATHS: list[str] = _exclude(
    _all_paths(MULTIMODAL_EMBEDDING_MODELS, include_gated=_include_gated_flag)
)
ALL_EMBED_PATHS: list[str] = _exclude(
    _all_paths(EMBEDDING_MODELS, include_gated=_include_gated_flag)
)
ALL_MASKED_LM_PATHS: list[str] = _exclude(
    _all_paths(MASKED_LM_MODELS, include_gated=_include_gated_flag)
)
ALL_QUESTION_ANSWERING_PATHS: list[str] = _exclude(
    _all_paths(QUESTION_ANSWERING_MODELS, include_gated=_include_gated_flag)
)
ALL_TOKEN_CLASSIFICATION_PATHS: list[str] = _exclude(
    _all_paths(TOKEN_CLASSIFICATION_MODELS, include_gated=_include_gated_flag)
)
ALL_TIME_SERIES_PATHS: list[str] = _exclude(
    _all_paths(TIME_SERIES_MODELS, include_gated=_include_gated_flag)
)
ALL_CTC_PATHS: list[str] = _exclude(
    _all_paths(CTC_MODELS, include_gated=_include_gated_flag)
)
ALL_TRANSDUCER_PATHS: list[str] = _exclude(
    _all_paths(TRANSDUCER_MODELS, include_gated=_include_gated_flag)
)
ALL_STRUCTURED_DECISION_PATHS: list[str] = _exclude(
    _all_paths(STRUCTURED_DECISION_MODELS, include_gated=_include_gated_flag)
)
ALL_DECISION_PATHS: list[str] = _exclude(
    _all_paths(DECISION_MODELS, include_gated=_include_gated_flag)
)
GLOBAL_ALL_VISION_PATHS: list[str] = _exclude(
    _all_paths(
        VISION_MODELS,
        include_gated=_include_gated_flag,
        predicate=lambda info: info.get("kind") == "vlm",
    ),
    arch_specific=False,
)
ALL_VISION_PATHS: list[str] = _exclude(GLOBAL_ALL_VISION_PATHS)
ALL_IMAGE_CLASSIFICATION_PATHS: list[str] = _exclude(
    _all_paths(IMAGE_CLASSIFICATION_MODELS, include_gated=_include_gated_flag)
)


# Every registered checkpoint the weekly push-to-clickhouse scan evaluates by name,
# alongside its ranked top-K lists and the curated files (see
# tests/spyre/weekly_generation/model_fetcher.py). All entries -- not one
# representative per adapter -- because the point is a weekly check that each
# registered checkpoint still works. Gated and trust_remote_code entries are always
# left out, regardless of SPYRE_INCLUDE_GATED / SPYRE_INCLUDE_TRUST_REMOTE_CODE: the
# scan runs unattended and must not depend on per-environment opt-ins. Only the two
# registries the scan has an evaluator for are included: token-compare (generative,
# minus drafters and diffusion, which are not autoregressive LMs) and the text
# SentenceTransformers embed-compare (embedding).
WEEKLY_SCAN_GENERATIVE_PATHS: list[str] = _exclude(
    _all_paths(
        CAUSAL_LM_MODELS,
        include_gated=False,
        include_trust_remote_code=False,
        predicate=lambda info: info.get("kind") not in (*DRAFTER_KINDS, "diffusion"),
    )
)
WEEKLY_SCAN_EMBEDDING_PATHS: list[str] = _exclude(
    _all_paths(EMBEDDING_MODELS, include_gated=False, include_trust_remote_code=False)
)
# Vision: multimodal image+text -> text VLMs only (verified with the teacher-forced
# VLM compare); ``kind="tower"`` entries (bare vision encoders) are skipped.
WEEKLY_SCAN_VISION_PATHS: list[str] = _exclude(
    _all_paths(
        VISION_MODELS,
        include_gated=False,
        include_trust_remote_code=False,
        predicate=lambda info: info.get("kind") == "vlm",
    )
)


def _non_blocking(models: dict[str, dict], keys: tuple[str, ...]) -> dict[str, str]:
    """Build a ``{path: xfail reason}`` table from registry keys."""
    return {
        models[key]["path"]: (
            f"{key}: temporarily non-blocking signal for specific models"
        )
        for key in keys
    }


# Non-blocking models (xfail, non-strict); remove an entry once it's been stably
# green so its Spyre tests go back to gating CI normally.
#
# The tables are per-harness rather than one merged dict because a path can name
# two different adapters — google/gemma-4-12B-it is both ``gemma4_google`` (causal)
# and ``gemma4_mm`` (VLM).
NON_BLOCKING_CAUSAL_MODELS: dict[str, str] = _non_blocking(
    CAUSAL_LM_MODELS,
    ("gemma2_2b_unsloth",),  # small gap that happens to flip token for test prompt
)

# Only the torchrun smoke suite expects these custom loaders to drop tp_plan.
# Keep the checkpoints in the daily matrix so newly working TP reports XPASS.
MULTICARD_UNSHARDED_XFAILS: dict[str, str] = {
    CAUSAL_LM_MODELS[key]["path"]: (
        f"{CAUSAL_LM_MODELS[key]['adapter']} does not accept tp_plan"
    )
    for key in ("granite-vision", "mistral3", "ministral3", "ministral3_8b")
}

NON_BLOCKING_VISION_MODELS: dict[str, str] = _non_blocking(
    VISION_MODELS,
    # bf16 near-tie top-8 expert flips (256 experts) push prefill logit cosine
    # below MIN_COSINE; stock CPU drops to ~0.90 from left padding alone (#971)
    ("qwen4_35b_a3b_vision_mm",),
)


def xfail_non_blocking(paths: list[str], *, table: dict[str, str]) -> list[object]:
    """Wrap entries of ``paths`` found in ``table`` with a non-strict xfail.

    The test still runs and its outcome (PASS/FAIL) is visible in the report,
    but a failure won't fail the pytest run or block CI.
    """
    import pytest

    return [
        (
            pytest.param(
                path,
                marks=pytest.mark.xfail(reason=table[path], strict=False),
                id=path,
            )
            if path in table
            else path
        )
        for path in paths
    ]


RERANKER_MODELS = {
    # hf_xlm_roberta.py
    "bge_reranker_v2_m3": {
        "name": "BGE Reranker v2 M3",
        "path": "BAAI/bge-reranker-v2-m3",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.5b",
    },
}

RERANKER_PATHS: list[str] = _exclude([m["path"] for m in RERANKER_MODELS.values()])
# No per-adapter reduction for rerankers yet, so this equals RERANKER_PATHS -- kept separate so every category (see ALL_CAUSAL_PATHS et al.) follows the same pattern.
ALL_RERANKER_PATHS: list[str] = list(RERANKER_PATHS)


# Sequence-classification models — multi-label classifiers that return
# ``[B, num_labels]`` logits.  Exercised by
# ``tests/cpu/test_seq_classification_cpu_accuracy.py``.
SEQ_CLASSIFICATION_MODELS = {
    # hf_distilbert.py
    "distilbert_sst2": {
        "name": "DistilBERT base uncased finetuned SST-2",
        "path": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "adapter": "hf_distilbert.py",
        "size": "0.07b",
        "test_inputs": [
            "This movie was fantastic.",
            "This movie was absolutely terrible.",
            "I loved every minute of it.",
        ],
        "expected_ids": [1, 0, 1],
    },
    # hf_xlm_roberta.py (RobertaConfig → same adapter as XLM-R / reranker)
    "roberta_mnli": {
        "name": "RoBERTa large MNLI",
        "path": "FacebookAI/roberta-large-mnli",
        "adapter": "hf_xlm_roberta.py",
        "size": "0.36b",
        "test_inputs": [
            (
                "The capital of France is Paris.",
                "Paris is the capital of France.",
            ),
            ("A man is eating lunch.", "Nobody is eating."),
            (
                "A woman is reading a book.",
                "The woman is reading a mystery novel.",
            ),
        ],
        "expected_ids": [2, 0, 1],
    },
}

NON_BLOCKING_SEQUENCE_CLASSIFICATION_MODELS: dict[str, str] = _non_blocking(
    SEQ_CLASSIFICATION_MODELS,
    (),
)


def sequence_classification_test_case(
    model_path: str,
) -> tuple[list[str] | list[tuple[str, str]], list[int]]:
    """Return task-appropriate inputs and expected labels for a classifier."""
    normalized_path = model_path.lower().replace("\\", "/")
    for model in SEQ_CLASSIFICATION_MODELS.values():
        registered_path = model["path"].lower()
        cache_path = registered_path.replace("/", "--")
        if normalized_path == registered_path or cache_path in normalized_path:
            return model["test_inputs"], model["expected_ids"]
    raise ValueError(
        f"No task-appropriate sequence-classification inputs registered for {model_path!r}"
    )


SEQ_CLASSIFICATION_PATHS: list[str] = _exclude(
    _select_representative_paths(
        SEQ_CLASSIFICATION_MODELS, include_gated=_include_gated_flag
    )
)
ALL_SEQ_CLASSIFICATION_PATHS: list[str] = _exclude(
    _all_paths(SEQ_CLASSIFICATION_MODELS, include_gated=_include_gated_flag)
)


def get_load_test_paths() -> frozenset[str]:
    """Return all valid registered model paths exercised by load tests."""
    return frozenset(
        CAUSAL_PATHS
        + EMBED_PATHS
        + MASKED_LM_PATHS
        + QUESTION_ANSWERING_PATHS
        + SEQ_CLASSIFICATION_PATHS
        + TOKEN_CLASSIFICATION_PATHS
    )


def resolve_load_test_models(
    raw_models: list[str],
) -> tuple[list[str], list[str]]:
    """Partition requested model paths into (valid_models_to_run, invalid_models).

    Models excluded on the current architecture are filtered out as intentional skips.
    Any remaining model not present in registered load test paths is returned as invalid.
    """
    excluded = _load_excluded_paths()
    valid_load_paths = get_load_test_paths()
    to_run: list[str] = []
    invalid: list[str] = []
    for model in raw_models:
        if model in excluded:
            continue
        if model in valid_load_paths:
            to_run.append(model)
        else:
            invalid.append(model)
    return to_run, invalid
