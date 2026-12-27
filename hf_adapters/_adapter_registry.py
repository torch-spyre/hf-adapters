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

"""Shared adapter selection without importing unrelated adapter implementations."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from types import ModuleType

from transformers import (
    AlbertConfig,
    BertConfig,
    CamembertConfig,
    CLIPConfig,
    DistilBertConfig,
    EmbeddingGemma2Config,
    EmbeddingGemma2TextConfig,
    ExaoneConfig,
    Gemma2Config,
    Gemma3Config,
    Gemma3TextConfig,
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    GPT2Config,
    GPTNeoConfig,
    GPTNeoXConfig,
    GptOssConfig,
    Granite4VisionConfig,
    GraniteConfig,
    GraniteMoeHybridConfig,
    GraniteSWAConfig,
    GteConfig,
    Lfm2Config,
    LlamaConfig,
    MinistralConfig,
    Mistral3Config,
    MistralConfig,
    ModernBertConfig,
    MPNetConfig,
    MuseGlimmerConfig,
    NemotronHConfig,
    NomicBertConfig,
    Olmo2Config,
    Olmo3Config,
    OlmoConfig,
    OlmoeConfig,
    OPTConfig,
    Phi3Config,
    PreTrainedModel,
    Qwen2Config,
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3VLConfig,
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    RobertaConfig,
    SiglipConfig,
    SmolLM3Config,
    XLMRobertaConfig,
)
from transformers.configuration_utils import PretrainedConfig
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)

from hf_adapters.hf_common import SpyreNoAdapterError

CONFIG_TO_ADAPTER_MODULE_NAMES: dict[type[PretrainedConfig], str] = {
    AlbertConfig: "hf_albert",
    BertConfig: "hf_bert",
    CLIPConfig: "hf_clip",
    DiffusionGemmaConfig: "hf_diffusion_gemma",
    DistilBertConfig: "hf_distilbert",
    EmbeddingGemma2Config: "hf_embeddinggemma2",
    EmbeddingGemma2TextConfig: "hf_embeddinggemma2",
    ExaoneConfig: "hf_llama",
    Gemma2Config: "hf_gemma2",
    Gemma3Config: "hf_gemma3",
    Gemma3TextConfig: "hf_gemma3",
    Gemma4Config: "hf_gemma4",
    Gemma4TextConfig: "hf_gemma4",
    Gemma4UnifiedConfig: "hf_gemma4",
    Gemma4UnifiedTextConfig: "hf_gemma4",
    GPT2Config: "hf_gpt2",
    GPTNeoConfig: "hf_gpt_neo",
    GPTNeoXConfig: "hf_gpt_neox",
    GteConfig: "hf_gte",
    GptOssConfig: "hf_gpt_oss",
    Granite4VisionConfig: "hf_granite_vision",
    GraniteConfig: "hf_granite",
    GraniteMoeHybridConfig: "hf_granitemoehybrid",
    GraniteSWAConfig: "hf_granite_swa",
    Lfm2Config: "hf_lfm2",
    LlamaConfig: "hf_llama",
    MistralConfig: "hf_mistral",
    MinistralConfig: "hf_ministral",
    Mistral3Config: "hf_mistral3",
    ModernBertConfig: "hf_modernbert",
    MPNetConfig: "hf_mpnet",
    MuseGlimmerConfig: "hf_muse_glimmer",
    NemotronHConfig: "hf_nemotron_h",
    NomicBertConfig: "hf_gte",
    OlmoConfig: "hf_olmo",
    Olmo2Config: "hf_olmo2",
    Olmo3Config: "hf_olmo3",
    OlmoeConfig: "hf_olmoe",
    OPTConfig: "hf_opt",
    Phi3Config: "hf_phi3",
    Qwen2Config: "hf_qwen2",
    Qwen3Config: "hf_qwen3",
    Qwen3_5Config: "hf_qwen3_5",
    Qwen3_5TextConfig: "hf_qwen3_5",
    Qwen3_5MoeConfig: "hf_qwen3_5_moe",
    Qwen3_5MoeTextConfig: "hf_qwen3_5_moe",
    Qwen4MoeConfig: "hf_qwen4_moe",
    Qwen4MoeTextConfig: "hf_qwen4_moe",
    RobertaConfig: "hf_xlm_roberta",
    CamembertConfig: "hf_xlm_roberta",
    SiglipConfig: "hf_siglip",
    SmolLM3Config: "hf_smollm3",
    XLMRobertaConfig: "hf_xlm_roberta",
}

# Generative Qwen3-VL checkpoints share the embedding checkpoint's config
# and architecture. Match only the verified checkpoint in the generic loader.
CHECKPOINT_TO_ADAPTER_MODULE_NAMES: dict[tuple[str, type[PretrainedConfig]], str] = {
    ("Qwen/Qwen3-VL-Embedding-2B", Qwen3VLConfig): "hf_qwen3_vl_embedding",
}

# Architecture-name mapping — consulted BEFORE the config-class map. DSpark
# speculative-decoding *drafters* reuse their base model's config class
# (``Qwen3Config`` / ``Gemma4TextConfig`` / ``GraniteConfig``) but carry a
# distinct ``architectures`` entry (``*DSparkModel``). Config-class dispatch alone
# would route them to the *target* adapter; keying on the architecture name sends
# them to the drafter adapter instead. Normal targets have no entry here and fall
# through to ``CONFIG_TO_ADAPTER_MODULE_NAMES`` unchanged.
ARCH_TO_ADAPTER_MODULE_NAMES: dict[str, str] = {
    "Qwen3DSparkModel": "hf_dspark_qwen3",
    "Gemma4DSparkModel": "hf_dspark_gemma4",
    "GraniteDSparkModel": "hf_dspark_granite",
    # XPress drafters (DFlash backbone + causal refiner) ship a plain Qwen3Config.
    "Qwen3XPressModel": "hf_xpress_qwen3",
    "ParamBharatGenForCausalLM": "hf_bharatgen",
}


# Forecasting libraries don't all register their configs with AutoConfig.
# Store the stock prediction class alongside the adapter, importing optional
# packages only after matching a model type. Never import a path from config.json.
TIME_SERIES_ADAPTERS: dict[str, tuple[str, str]] = {
    "flowstate": ("hf_flowstate", "tsfm_public.FlowStateForPrediction"),
    "patchtst_fm": ("hf_patchtst_fm", "tsfm_public.PatchTSTFMForPrediction"),
}


def resolve_time_series_adapter(
    model_name_or_path: str | os.PathLike[str],
) -> tuple[ModuleType, type[PreTrainedModel]]:
    config, _ = PretrainedConfig.get_config_dict(model_name_or_path)
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in TIME_SERIES_ADAPTERS:
        raise SpyreNoAdapterError(
            f"No time-series prediction adapter for {model_type!r}. "
            f"Supported model types: {', '.join(sorted(TIME_SERIES_ADAPTERS))}"
        )
    adapter, class_path = TIME_SERIES_ADAPTERS[model_type]
    package, _, class_name = class_path.rpartition(".")
    try:
        library = importlib.import_module(package)
    except ModuleNotFoundError as exc:
        if exc.name != package:
            raise
        raise ImportError(
            f"{model_type} requires {package}. Install the time-series extra with "
            "`uv sync --group spyre --extra time-series` on Python 3.11–3.13."
        ) from exc
    return _load_adapter(adapter), getattr(library, class_name)


def _load_adapter(adapter: str | ModuleType) -> ModuleType:
    if isinstance(adapter, str):
        return importlib.import_module(f"hf_adapters.{adapter}")
    return adapter


def resolve_adapter_for_config(
    config: PretrainedConfig,
    mapping: Mapping[
        type[PretrainedConfig], str | ModuleType
    ] = CONFIG_TO_ADAPTER_MODULE_NAMES,
    *,
    checkpoint: str | None = None,
) -> ModuleType:
    """Select an adapter from an existing config, without preparing the model.

    Architecture overrides take precedence over config-class dispatch. Imports
    are deferred until selection so execution need not load the auto-loader or
    unrelated adapters. Callers retain responsibility for mode-specific checks.
    """
    for architecture in getattr(config, "architectures", None) or []:
        if architecture in ARCH_TO_ADAPTER_MODULE_NAMES:
            return _load_adapter(ARCH_TO_ADAPTER_MODULE_NAMES[architecture])

    if checkpoint is not None:
        override = CHECKPOINT_TO_ADAPTER_MODULE_NAMES.get((checkpoint, type(config)))
        if override is not None:
            return _load_adapter(override)

    if type(config) not in mapping:
        raise SpyreNoAdapterError(
            f"Config type {type(config).__name__} is not supported"
        )
    adapter = _load_adapter(mapping[type(config)])
    if adapter.__name__ == "hf_adapters.hf_mistral3" and not getattr(
        config.get_text_config(), "is_causal", True
    ):
        return _load_adapter("hf_mistral3_embed")
    if adapter.__name__ == "hf_adapters.hf_gemma4":
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "enable_moe_block", False):
            return _load_adapter("hf_gemma4_moe")
    return adapter
