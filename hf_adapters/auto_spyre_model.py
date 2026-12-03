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
Unified auto-loading interface for HuggingFace Transformers models on Spyre.

Provides a HuggingFace-style API that automatically selects the correct
adapter based on the model's config type.

Usage::

    from hf_adapters import AutoSpyreModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoSpyreModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
    inputs = tokenizer(["Hello!"], return_tensors="pt", padding=True)
    sequences = model.generate(**inputs, max_new_tokens=32)
    outputs = tokenizer.batch_decode(
        sequences[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )

The model is automatically prepared for Spyre (RoPE precomputation, RMSNorm
patching, LM head padding, compiled blocks) and moved to the Spyre device.
A `generate` method is attached to the model that handles the block-padded
prefill + single-token decode generation loop.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import MethodType, ModuleType
from typing import Any, Optional, Union

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForCTC,
    AutoModelForDecision,
    AutoModelForImageTextToText,
    AutoModelForMaskedLM,
    AutoModelForQuestionAnswering,
    AutoModelForRNNT,
    AutoModelForSequenceClassification,
    AutoModelForTDT,
    AutoModelForTokenClassification,
    BertConfig,
    CamembertConfig,
    CLIPConfig,
    DistilBertConfig,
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
    Granite4VisionConfig,
    GraniteConfig,
    GraniteMoeHybridConfig,
    GraniteSWAConfig,
    Lfm2Config,
    LlamaConfig,
    MistralConfig,
    ModernBertConfig,
    MPNetConfig,
    MuseGlimmerConfig,
    Olmo2Config,
    OlmoConfig,
    OlmoeConfig,
    OPTConfig,
    ParakeetCTCConfig,
    ParakeetRNNTConfig,
    ParakeetTDTConfig,
    Phi3Config,
    PreTrainedModel,
    Qwen2Config,
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    RobertaConfig,
    SiglipConfig,
    SmolLM3Config,
    XLMRobertaConfig,
)
from transformers.configuration_utils import PretrainedConfig
from transformers.generation import GenerateDecoderOnlyOutput
from transformers.modeling_outputs import (
    BaseModelOutput,
    CausalLMOutput,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)
from transformers.models.ministral.configuration_ministral import MinistralConfig
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config

import hf_adapters.hf_common as hf_common
from hf_adapters import (
    hf_bert,
    hf_bharatgen,
    hf_clip,
    hf_diffusion_gemma,
    hf_distilbert,
    hf_dspark_gemma4,
    hf_dspark_granite,
    hf_dspark_qwen3,
    hf_gemma2,
    hf_gemma3,
    hf_gemma4,
    hf_gemma4_mm,
    hf_gemma4_moe,
    hf_gpt2,
    hf_gpt_neo,
    hf_gpt_neox,
    hf_granite,
    hf_granite_swa,
    hf_granite_vision,
    hf_granite_vision_mm,
    hf_granitemoehybrid,
    hf_lfm2,
    hf_llama,
    hf_ministral,
    hf_mistral,
    hf_mistral3,
    hf_mistral3_vision_mm,
    hf_modernbert,
    hf_mpnet,
    hf_muse_glimmer,
    hf_muse_glimmer_mm,
    hf_olmo,
    hf_olmo2,
    hf_olmoe,
    hf_opt,
    hf_parakeet,
    hf_phi3,
    hf_qwen2,
    hf_qwen3,
    hf_qwen3_5,
    hf_qwen3_5_decision,
    hf_qwen3_5_moe,
    hf_siglip,
    hf_smollm3,
    hf_xlm_roberta,
    hf_xpress_qwen3,
)
from hf_adapters._model_loading import model_subfolder
from hf_adapters.hf_common import (
    SpyreNoAdapterError,
    SpyreUnsupportedFeatureError,
    SpyreUnsupportedModelError,
    assert_spyre_dimensions,
    bind_method,
    get_backbone,
    load_model_common,
    move_model_to_spyre,
    prefill_embed,
)

CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[type[PretrainedConfig], ModuleType] = {
    BertConfig: hf_bert,
    CLIPConfig: hf_clip,
    DiffusionGemmaConfig: hf_diffusion_gemma,
    DistilBertConfig: hf_distilbert,
    Gemma2Config: hf_gemma2,
    Gemma3Config: hf_gemma3,
    Gemma3TextConfig: hf_gemma3,
    Gemma4Config: hf_gemma4,
    Gemma4TextConfig: hf_gemma4,
    Gemma4UnifiedConfig: hf_gemma4,
    Gemma4UnifiedTextConfig: hf_gemma4,
    GPT2Config: hf_gpt2,
    GPTNeoConfig: hf_gpt_neo,
    GPTNeoXConfig: hf_gpt_neox,
    Granite4VisionConfig: hf_granite_vision,
    GraniteConfig: hf_granite,
    GraniteMoeHybridConfig: hf_granitemoehybrid,
    GraniteSWAConfig: hf_granite_swa,
    Lfm2Config: hf_lfm2,
    LlamaConfig: hf_llama,
    MistralConfig: hf_mistral,
    MinistralConfig: hf_ministral,
    Mistral3Config: hf_mistral3,
    ModernBertConfig: hf_modernbert,
    MPNetConfig: hf_mpnet,
    MuseGlimmerConfig: hf_muse_glimmer,
    OlmoConfig: hf_olmo,
    Olmo2Config: hf_olmo2,
    OlmoeConfig: hf_olmoe,
    OPTConfig: hf_opt,
    Phi3Config: hf_phi3,
    Qwen2Config: hf_qwen2,
    Qwen3Config: hf_qwen3,
    Qwen3_5Config: hf_qwen3_5,
    Qwen3_5TextConfig: hf_qwen3_5,
    Qwen3_5MoeConfig: hf_qwen3_5_moe,
    Qwen3_5MoeTextConfig: hf_qwen3_5_moe,
    RobertaConfig: hf_xlm_roberta,
    # CamembertModel subclasses RobertaModel unchanged (same layers, weight
    # names and fairseq-style position ids), so the RoBERTa adapter applies as-is.
    CamembertConfig: hf_xlm_roberta,
    SiglipConfig: hf_siglip,
    SmolLM3Config: hf_smollm3,
    XLMRobertaConfig: hf_xlm_roberta,
}

# Architecture-name mapping — consulted BEFORE the config-class map. DSpark
# speculative-decoding *drafters* reuse their base model's config class
# (``Qwen3Config`` / ``Gemma4TextConfig`` / ``GraniteConfig``) but carry a
# distinct ``architectures`` entry (``*DSparkModel``). Config-class dispatch alone
# would route them to the *target* adapter; keying on the architecture name sends
# them to the drafter adapter instead. Normal targets have no entry here and fall
# through to ``CONFIG_TO_ADAPTER_MODULE_MAPPING`` unchanged.
ARCH_TO_ADAPTER_MODULE_MAPPING: dict[str, ModuleType] = {
    "Qwen3DSparkModel": hf_dspark_qwen3,
    "Gemma4DSparkModel": hf_dspark_gemma4,
    "GraniteDSparkModel": hf_dspark_granite,
    # XPress drafters (DFlash backbone + causal refiner) ship a plain Qwen3Config.
    "Qwen3XPressModel": hf_xpress_qwen3,
    "ParamBharatGenForCausalLM": hf_bharatgen,
}

# Multimodal (image-text-to-text) mapping — used by
# ``AutoSpyreModelForImageTextToText``. A multimodal checkpoint's config (e.g.
# Granite4VisionConfig) appears here mapped to the *combined* two-tower adapter,
# and in CONFIG_TO_ADAPTER_MODULE_MAPPING mapped to the *text-only* adapter
# (used by AutoSpyreModelForCausalLM). The auto class selects which.
IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[
    type[PretrainedConfig], ModuleType
] = {
    Gemma4Config: hf_gemma4_mm,
    Gemma4UnifiedConfig: hf_gemma4_mm,
    Granite4VisionConfig: hf_granite_vision_mm,
    Mistral3Config: hf_mistral3_vision_mm,
    MuseGlimmerConfig: hf_muse_glimmer_mm,
}

# Sequence-classification mapping — used by
# ``AutoSpyreModelForSequenceClassification``.
SEQUENCE_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[
    type[PretrainedConfig], ModuleType
] = {
    DistilBertConfig: hf_distilbert,
    XLMRobertaConfig: hf_xlm_roberta,
    RobertaConfig: hf_xlm_roberta,
}

# Token-classification (NER / POS) mapping — used by
# ``AutoSpyreModelForTokenClassification``.
TOKEN_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[
    type[PretrainedConfig], ModuleType
] = {
    BertConfig: hf_bert,
    RobertaConfig: hf_xlm_roberta,
}

# CTC speech-recognition mapping — used by ``AutoSpyreModelForCTC``.
CTC_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[type[PretrainedConfig], ModuleType] = {
    ParakeetCTCConfig: hf_parakeet,
}

# Transducer speech-recognition mappings — used by ``AutoSpyreModelForRNNT`` and
# ``AutoSpyreModelForTDT``. Same encoder adapter as CTC; the decoder stays stock.
RNNT_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[type[PretrainedConfig], ModuleType] = {
    ParakeetRNNTConfig: hf_parakeet,
}
TDT_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[type[PretrainedConfig], ModuleType] = {
    ParakeetTDTConfig: hf_parakeet,
}

# Decision mapping — used by ``AutoSpyreModelForDecision``. Decision checkpoints
# that ship their head next to the backbone weights carry the backbone's config;
# the decision adapter prepares that backbone for hidden-state readouts.
DECISION_CONFIG_TO_ADAPTER_MODULE_MAPPING: dict[type[PretrainedConfig], ModuleType] = {
    Qwen3_5Config: hf_qwen3_5_decision,
}


@dataclass(frozen=True)
class ModelDTypePolicy:
    dtype: torch.dtype | None = None
    cpu_dtype: torch.dtype | None = None


MODEL_DTYPE_POLICIES: dict[str, ModelDTypePolicy] = {
    "convaiinnovations/laya": ModelDTypePolicy(dtype=torch.float16),
    "google/embeddinggemma-300m": ModelDTypePolicy(dtype=torch.bfloat16),
    "ibm-granite/granite-4.0-1b-base": ModelDTypePolicy(cpu_dtype=torch.float32),
    "ibm-granite/granite-4.0-1b": ModelDTypePolicy(cpu_dtype=torch.float32),
}


def _load_model_config(
    model_name_or_path: str | os.PathLike[str],
    trust_remote_code: bool | None = None,
) -> PretrainedConfig | None:
    """Load the configuration from the same repository location as the weights."""
    try:
        config: PretrainedConfig = AutoConfig.from_pretrained(
            model_name_or_path,
            subfolder=model_subfolder(model_name_or_path),
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        return None
    return config


def dtype_for_model_path(
    model_name_or_path: Union[str, os.PathLike[str]],
    target_device: str | torch.device,
    trust_remote_code: bool | None = None,
) -> torch.dtype:
    """Resolve one concrete dtype before loading a model."""
    # trust_remote_code is forwarded to AutoConfig.from_pretrained only when the
    # dtype has to be read from the config (no explicit policy). Checkpoints that
    # ship custom config code otherwise block on an interactive opt-in prompt
    # here, before the load ever reaches from_pretrained.

    device_str = (
        target_device.type
        if isinstance(target_device, torch.device)
        else target_device.split(":", 1)[0]
    )
    policy = MODEL_DTYPE_POLICIES.get(os.fspath(model_name_or_path), ModelDTypePolicy())
    if device_str == "cpu" and policy.cpu_dtype is not None:
        dtype = policy.cpu_dtype
    elif policy.dtype is not None:
        dtype = policy.dtype
    else:
        config = _load_model_config(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        text_config = getattr(config, "text_config", None)
        dtype = (
            getattr(text_config, "dtype", None)
            or getattr(config, "dtype", None)
            or torch.float16
        )

    if dtype == torch.float32 and device_str == "spyre":
        dtype = torch.float16

    return dtype


def resolve_adapter_module(
    model_name_or_path: Union[str, os.PathLike[str]],
    mapping: dict[
        type[PretrainedConfig], ModuleType
    ] = CONFIG_TO_ADAPTER_MODULE_MAPPING,
    trust_remote_code: bool | None = None,
) -> ModuleType:
    model_config = _load_model_config(
        model_name_or_path, trust_remote_code=trust_remote_code
    )
    if model_config is None:
        raise SpyreNoAdapterError(f"Could not load config for {model_name_or_path}")

    # Architecture-name dispatch first: DSpark drafters share their base model's
    # config class but carry a distinct ``*DSparkModel`` architecture, so route on
    # the architecture name before falling through to config-class dispatch.
    adapter_module: ModuleType
    for arch in getattr(model_config, "architectures", None) or []:
        if arch in ARCH_TO_ADAPTER_MODULE_MAPPING:
            adapter_module = ARCH_TO_ADAPTER_MODULE_MAPPING[arch]
            break
    else:
        if type(model_config) not in mapping:
            raise SpyreNoAdapterError(
                f"Model {model_name_or_path} of type {type(model_config)} "
                "is not supported"
            )

        adapter_module = mapping[type(model_config)]
        if adapter_module is hf_gemma4:
            text_cfg: PretrainedConfig = getattr(
                model_config, "text_config", model_config
            )
            if getattr(text_cfg, "enable_moe_block", False):
                adapter_module = hf_gemma4_moe

    assert_spyre_dimensions(
        model_config,
        model_name=str(model_name_or_path),
        config_names=getattr(adapter_module, "SPYRE_DIMENSION_CONFIGS", ()),
        padded_dimensions=getattr(adapter_module, "SPYRE_PADDED_DIMENSIONS", ()),
    )
    return adapter_module


class AutoSpyreModel:
    """Load an HF model via ``transformers.AutoModel`` and prepare it for Spyre.

    ``AutoModel`` is the generic auto-class: it dispatches based on the model
    config and may return any of several model classes (often, but not always,
    the bare backbone). Use a more specific ``AutoSpyreModelFor*`` subclass
    when the task is known.
    """

    _auto_model_cls = AutoModel
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path=model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        if dtype is None:
            dtype = dtype_for_model_path(
                model_name_or_path,
                target_device=hf_common.DEVICE,
                trust_remote_code=trust_remote_code,
            )

        model: PreTrainedModel = load_model_common(
            model_name_or_path,
            module,
            dtype,
            auto_model_cls=cls._auto_model_cls,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )
        move_model_to_spyre(model, module, dtype)
        return model


class AutoSpyreModelForCausalLM(AutoSpyreModel):
    """Load an HF causal-LM model and prepare it for Spyre.

    Attaches a Spyre-aware ``generate`` method that runs the block-padded
    prefill + single-token decode loop.
    """

    _auto_model_cls = AutoModelForCausalLM  # type: ignore[assignment]

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        if getattr(module, "_is_encoder_only", False):
            raise SpyreUnsupportedModelError(
                "Generation is not currently supported for encoder-only architectures"
            )

        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )

        def model_generate(
            self: PreTrainedModel,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ):
            if hasattr(module, "generate"):
                return module.generate(self, input_ids, attention_mask, **kwargs)

            from hf_adapters.hf_common import generate

            return generate(
                module._run_forward,
                self,
                input_ids,
                attention_mask=attention_mask,
                prefill_backbone_fn=module._run_backbone_forward,
                **kwargs,
            )

        bind_method(model, "generate", model_generate)

        return model


def _validate_encoder_task_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor | None,
    *,
    position_ids: torch.Tensor | None = None,
    head_mask: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
) -> None:
    """Validate the inference-only forward contract shared by encoder tasks."""
    if inputs_embeds is not None:
        raise SpyreUnsupportedFeatureError(
            "inputs_embeds is not currently supported on Spyre"
        )
    if input_ids is None:
        raise ValueError("input_ids must be provided")
    if position_ids is not None:
        raise SpyreUnsupportedFeatureError(
            "Custom position_ids are not currently supported on Spyre"
        )
    if head_mask is not None:
        raise SpyreUnsupportedFeatureError(
            "head_mask is not currently supported on Spyre"
        )
    if labels is not None or model.training:
        raise SpyreUnsupportedFeatureError(
            "Loss computation and training are not currently supported"
        )
    if output_attentions:
        raise SpyreUnsupportedFeatureError(
            "output_attentions is not currently supported on Spyre"
        )
    if output_hidden_states:
        raise SpyreUnsupportedFeatureError(
            "output_hidden_states is not currently supported on Spyre"
        )


class AutoSpyreModelForMaskedLM(AutoSpyreModel):
    """Load an HF masked-LM model with its encoder on Spyre.

    The complete masked-LM task head remains on CPU. The native forward returns
    a ``MaskedLMOutput`` whose logits are on CPU.
    """

    _auto_model_cls = AutoModelForMaskedLM  # type: ignore[assignment]

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )

        def model_forward(
            self: PreTrainedModel,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            head_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            encoder_hidden_states: torch.Tensor | None = None,
            encoder_attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            **kwargs: Any,
        ):
            from hf_adapters.hf_common import prefill_masked_lm

            if encoder_hidden_states is not None or encoder_attention_mask is not None:
                raise SpyreUnsupportedFeatureError(
                    "Cross-attention inputs are not supported"
                )
            if kwargs:
                raise TypeError(f"Unsupported forward arguments: {sorted(kwargs)}")
            _validate_encoder_task_forward(
                self,
                input_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )
            if attention_mask is None and input_ids is not None:
                attention_mask = torch.ones_like(input_ids)

            logits = prefill_masked_lm(
                module._run_backbone_forward,
                self,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
            )
            use_return_dict = (
                return_dict if return_dict is not None else self.config.use_return_dict
            )
            if use_return_dict:
                return MaskedLMOutput(logits=logits)  # type: ignore[arg-type]
            return (logits,)

        bind_method(model, "forward", model_forward)
        return model


class AutoSpyreModelForQuestionAnswering(AutoSpyreModel):
    """Load an extractive-QA model with its encoder and head on Spyre."""

    _auto_model_cls = AutoModelForQuestionAnswering  # type: ignore[assignment]

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )
        if model.config.num_labels != 2:
            raise SpyreUnsupportedModelError(
                "Extractive question answering requires config.num_labels=2"
            )

        def model_forward(
            self: PreTrainedModel,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            head_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            start_positions: torch.Tensor | None = None,
            end_positions: torch.Tensor | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            **kwargs: Any,
        ):
            from hf_adapters.hf_common import prefill_question_answering

            if kwargs:
                raise TypeError(f"Unsupported forward arguments: {sorted(kwargs)}")
            positions = (
                start_positions if start_positions is not None else end_positions
            )
            _validate_encoder_task_forward(
                self,
                input_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=positions,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )
            if attention_mask is None and input_ids is not None:
                attention_mask = torch.ones_like(input_ids)
            start_logits, end_logits = prefill_question_answering(
                module._run_backbone_forward,
                self,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
            )
            use_return_dict = (
                return_dict if return_dict is not None else self.config.use_return_dict
            )
            if use_return_dict:
                return QuestionAnsweringModelOutput(
                    start_logits=start_logits, end_logits=end_logits
                )
            return start_logits, end_logits

        bind_method(model, "forward", model_forward)
        return model


class AutoSpyreModelForSequenceClassification(AutoSpyreModel):
    """Load a sequence-classification model with its encoder and head on Spyre.

    Loads via ``AutoModelForSequenceClassification`` and attaches a native
    ``forward`` that accepts standard Hugging Face sequence-classification inputs
    and returns a ``SequenceClassifierOutput`` with ``logits`` on CPU.
    """

    _auto_model_cls = AutoModelForSequenceClassification  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        SEQUENCE_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )

        def model_forward(
            self: PreTrainedModel,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            head_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            **kwargs: Any,
        ):
            from hf_adapters.hf_common import prefill_sequence_classification

            if kwargs:
                raise TypeError(f"Unsupported forward arguments: {sorted(kwargs)}")
            _validate_encoder_task_forward(
                self,
                input_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )
            if attention_mask is None and input_ids is not None:
                attention_mask = torch.ones_like(input_ids)

            logits = prefill_sequence_classification(
                module._run_backbone_forward,
                self,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
            ).float()
            use_return_dict = (
                return_dict if return_dict is not None else self.config.use_return_dict
            )
            if use_return_dict:
                return SequenceClassifierOutput(logits=logits)  # type: ignore[arg-type]
            return (logits,)

        bind_method(model, "forward", model_forward)
        return model


class AutoSpyreModelForTokenClassification(AutoSpyreModel):
    """Load a token-classification model with its encoder and head on Spyre.

    Loads via ``AutoModelForTokenClassification``, compiles the encoder
    backbone on Spyre, and attaches a native ``forward`` that takes
    right-padded ``input_ids`` / ``attention_mask`` and returns a standard
    ``TokenClassifierOutput`` with per-token ``logits`` on CPU.

    The ``classifier`` linear head runs on Spyre too, so only the
    ``[B, L, num_labels]`` logits are copied back rather than the full hidden
    state.

    Example::

        model = AutoSpyreModelForTokenClassification.from_pretrained(
            "dslim/bert-base-NER"
        )
        tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
        encoded = tokenizer(["John lives in New York"], return_tensors="pt",
                            padding=True, return_attention_mask=True)
        outputs = model(**encoded, return_dict=True)
        # outputs.logits: [B, L, num_labels] on CPU
    """

    _auto_model_cls = AutoModelForTokenClassification  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        TOKEN_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )

        def model_forward(
            self: PreTrainedModel,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            head_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            **kwargs: Any,
        ):
            from hf_adapters.hf_common import prefill_token_classification

            if kwargs:
                raise TypeError(f"Unsupported forward arguments: {sorted(kwargs)}")
            _validate_encoder_task_forward(
                self,
                input_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )
            if attention_mask is None and input_ids is not None:
                attention_mask = torch.ones_like(input_ids)

            logits = prefill_token_classification(
                module._run_backbone_forward,
                self,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
            ).float()
            use_return_dict = (
                return_dict if return_dict is not None else self.config.use_return_dict
            )
            if use_return_dict:
                return TokenClassifierOutput(logits=logits)  # type: ignore[arg-type]
            return (logits,)

        bind_method(model, "forward", model_forward)
        return model


class _AutoSpyreSpeechModel(AutoSpyreModel):
    """Shared loading for the Parakeet speech classes (CTC, RNN-T, TDT)."""

    @classmethod
    def _load_speech_model(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None,
        tp_plan: Optional[Union[dict, str]],
        trust_remote_code: bool | None,
        direct_to_device: bool = False,
    ) -> tuple[PreTrainedModel, ModuleType]:
        """Load with the same dtype as stock HF ``from_pretrained``.

        ``dtype`` resolves as in stock: the caller's ``dtype``, else the config's
        ``dtype`` (fp32 when the config has none). The model is loaded in that
        dtype and the CPU submodules keep it, so their weights equal a stock load
        with the same arguments.
        """
        if tp_plan is not None:
            raise SpyreUnsupportedFeatureError(
                "Tensor parallelism is not supported for speech-recognition models"
            )
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        if dtype is None:
            config = _load_model_config(
                model_name_or_path, trust_remote_code=trust_remote_code
            )
            config_dtype = getattr(config, "dtype", None)
            if isinstance(config_dtype, str):
                config_dtype = getattr(torch, config_dtype)
            dtype = config_dtype or torch.float32
        spyre_dtype = (
            dtype if dtype in (torch.bfloat16, torch.float16) else module.SPYRE_DTYPE
        )
        model: PreTrainedModel = load_model_common(
            model_name_or_path,
            module,
            dtype,
            auto_model_cls=cls._auto_model_cls,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )
        move_model_to_spyre(model, module, spyre_dtype)
        module.finalize_after_move(model, spyre_dtype, dtype)
        return model, module


class AutoSpyreModelForCTC(_AutoSpyreSpeechModel):
    """Load a CTC speech-recognition model with its encoder on Spyre.

    Loads via ``AutoModelForCTC`` and attaches ``forward`` and ``generate`` with
    the stock ``ParakeetForCTC`` call shapes: ``input_features`` and an optional
    ``attention_mask`` from the model's processor. ``forward`` returns a
    ``CausalLMOutput`` with ``logits`` on CPU; ``generate`` returns greedy CTC
    token ids for ``processor.batch_decode``. The adapter encodes fixed windows
    (see ``hf_parakeet``), so audio longer than one window has no attention
    context across window boundaries.

    Example::

        model = AutoSpyreModelForCTC.from_pretrained("nvidia/parakeet-ctc-0.6b")
        processor = AutoProcessor.from_pretrained("nvidia/parakeet-ctc-0.6b")
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
        ids = model.generate(**inputs)
        text = processor.batch_decode(ids, skip_special_tokens=True)
    """

    _auto_model_cls = AutoModelForCTC  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        CTC_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        model, module = cls._load_speech_model(
            model_name_or_path, dtype, tp_plan, trust_remote_code, direct_to_device
        )

        def _encode_logits(self, input_features, attention_mask):
            with torch.no_grad():
                return self.ctc_head(
                    module.encode(self, input_features, attention_mask)
                )

        def model_forward(
            self: PreTrainedModel,
            input_features: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            return_dict: bool | None = None,
            **kwargs: Any,
        ):
            if labels is not None:
                raise SpyreUnsupportedFeatureError(
                    "CTC loss (labels) is not supported on Spyre"
                )
            if kwargs:
                raise TypeError(f"Unsupported forward arguments: {sorted(kwargs)}")
            logits = _encode_logits(self, input_features, attention_mask)
            use_return_dict = (
                return_dict if return_dict is not None else self.config.return_dict
            )
            if use_return_dict:
                return CausalLMOutput(logits=logits)  # type: ignore[arg-type]
            return (logits,)

        def model_generate(
            self: PreTrainedModel,
            input_features: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            return_dict_in_generate: bool = False,
            **kwargs: Any,
        ):
            if kwargs:
                raise TypeError(f"Unsupported generate arguments: {sorted(kwargs)}")
            logits = _encode_logits(self, input_features, attention_mask)
            sequences = logits.argmax(dim=-1)
            if attention_mask is not None:  # mask padding exactly as stock HF does
                keep = module.output_mask(self, attention_mask, sequences.shape[1])
                sequences[~keep] = self.config.pad_token_id
            if return_dict_in_generate:
                from transformers.models.parakeet.modeling_parakeet import (
                    ParakeetCTCGenerateOutput,
                )

                return ParakeetCTCGenerateOutput(sequences=sequences, logits=logits)
            return sequences

        model.forward = MethodType(model_forward, model)  # type: ignore[assignment]
        model.generate = MethodType(model_generate, model)  # type: ignore[assignment]
        return model


class AutoSpyreModelForRNNT(_AutoSpyreSpeechModel):
    """Load an RNN-T speech-recognition model with its encoder on Spyre.

    Loads via ``AutoModelForRNNT`` and replaces only ``get_audio_features``, so
    the stock ``forward`` and ``generate`` (the transducer decoding loop: prediction
    network + joint) run unchanged on CPU over the Spyre encoder's outputs. Call
    it like stock HF; the encoder uses the same fixed windows as
    ``AutoSpyreModelForCTC``.

    Example::

        model = AutoSpyreModelForRNNT.from_pretrained("nvidia/parakeet-rnnt-0.6b")
        processor = AutoProcessor.from_pretrained("nvidia/parakeet-rnnt-0.6b")
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
        out = model.generate(**inputs)
        text = processor.batch_decode(out.sequences, skip_special_tokens=True)
    """

    _auto_model_cls = AutoModelForRNNT  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        RNNT_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        model, module = cls._load_speech_model(
            model_name_or_path, dtype, tp_plan, trust_remote_code, direct_to_device
        )

        def get_audio_features(
            self: PreTrainedModel,
            input_features: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_attention_mask: bool = True,
            **kwargs: Any,
        ):
            unsupported = sorted(
                k
                for k in ("output_hidden_states", "output_attentions")
                if kwargs.get(k)
            )
            if unsupported:
                raise SpyreUnsupportedFeatureError(
                    f"Unsupported audio-feature options on Spyre: {unsupported}"
                )
            out = module.audio_features(self, input_features, attention_mask)
            if not output_attention_mask:
                out.attention_mask = None
            return out

        model.get_audio_features = MethodType(get_audio_features, model)  # type: ignore[assignment]
        return model


class AutoSpyreModelForTDT(AutoSpyreModelForRNNT):
    """Load a TDT (token-and-duration transducer) model with its encoder on Spyre.

    Same as ``AutoSpyreModelForRNNT``, loading via ``AutoModelForTDT``; the stock
    TDT decoding loop (which also predicts how many frames to skip) runs on CPU.

    Example::

        model = AutoSpyreModelForTDT.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    """

    _auto_model_cls = AutoModelForTDT  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        TDT_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )


class AutoSpyreModelForDecision(AutoSpyreModel):
    """Load a decision model with its text decoder and decision head on Spyre.

    Loads via ``AutoModelForDecision``; score with the model's own ``decide``,
    as with stock Hugging Face. The backbone ``forward`` runs one right-padded
    readout prefill on Spyre and returns ``last_hidden_state`` on CPU, where
    ``decide`` reads the rows at the question marks. Text requests only.

    Example::

        model = AutoSpyreModelForDecision.from_pretrained("vllm-sr/d3-nano")
        tokenizer = AutoTokenizer.from_pretrained("vllm-sr/d3-nano")
        for inputs, questions in model.decision_config.prepare_inputs(
            request, tokenizer
        ):
            scores = model.decide(**inputs, decision_questions=questions)
    """

    _auto_model_cls = AutoModelForDecision  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        DECISION_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ) -> PreTrainedModel:
        if tp_plan is not None:
            raise SpyreUnsupportedFeatureError(
                "Tensor parallelism is not currently supported for decision models"
            )
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )
        text_decoder: PreTrainedModel = get_backbone(model)

        def backbone_forward(
            self: PreTrainedModel,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool | None = None,
            **kwargs: Any,
        ) -> BaseModelOutput:
            if kwargs:
                raise SpyreUnsupportedFeatureError(
                    f"Unsupported decision inputs on Spyre: {sorted(kwargs)}"
                )
            if inputs_embeds is not None:
                raise SpyreUnsupportedFeatureError(
                    "inputs_embeds is not currently supported on Spyre"
                )
            if input_ids is None:
                raise ValueError("input_ids must be provided")
            if use_cache:
                raise SpyreUnsupportedFeatureError(
                    "Decision readouts do not keep a KV cache"
                )
            input_ids = input_ids.to("cpu")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            hidden_states = prefill_embed(
                module._run_backbone_forward,
                text_decoder,
                input_ids,
                attention_mask.to("cpu"),
            )
            return BaseModelOutput(last_hidden_state=hidden_states.to("cpu"))

        backbone = model.base_model
        bind_method(backbone, "forward", backbone_forward)
        return model


def _run_vlm_text_forward(
    module: ModuleType,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
) -> torch.Tensor:
    """Run one text-only VLM decoder step through the adapter's shared backbone."""
    embed: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] = getattr(
        model, "_spyre_embed_tokens", hf_common.embed_text_tokens
    )
    logits: torch.Tensor = module._logits_from_embeds(
        model,
        embed(model, input_ids),
        position_ids,
        attention_mask,
        key_caches,
        value_caches,
        cache_index,
        input_ids=input_ids,
    )
    return logits


def _generate_image_text_to_text(
    module: ModuleType,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor | GenerateDecoderOnlyOutput:
    """Run multimodal prefill and text decode through the shared generation loop."""
    # Processor outputs consumed by this adapter rather than by generation config.
    adapter_input_names: tuple[str, ...] = module._GENERATION_INPUT_NAMES
    required_input_names: tuple[str, ...] = getattr(
        module, "_GENERATION_REQUIRED_INPUT_NAMES", adapter_input_names
    )
    missing = set(required_input_names) - set(kwargs)
    if missing:
        raise TypeError(
            f"Missing processor inputs for {module.__name__}: {sorted(missing)}"
        )
    adapter_inputs: dict[str, Any] = {
        name: kwargs.pop(name, None) for name in adapter_input_names
    }
    # Inputs keyed by token position need the same compaction/padding as input_ids.
    # The mapping value is the padding value for each tensor.
    aligned_specs: dict[str, Any] = module._GENERATION_TOKEN_ALIGNED_INPUTS
    token_aligned_inputs: dict[str, tuple[torch.Tensor, Any]] = {
        name: (adapter_inputs[name], pad_value)
        for name, pad_value in aligned_specs.items()
    }
    # Image tensors and metadata are passed to prefill unchanged.
    pass_through_inputs: dict[str, Any] = {
        name: value
        for name, value in adapter_inputs.items()
        if name not in aligned_specs
    }

    # Only prefill is multimodal; subsequent decode steps are ordinary text.
    run_forward_fn: Callable[..., torch.Tensor] = partial(_run_vlm_text_forward, module)
    prefill_fn: Callable[..., torch.Tensor] = partial(
        module._prefill_forward, logits_to_keep=1, **pass_through_inputs
    )

    return hf_common.generate(
        run_forward_fn,
        model,
        input_ids,
        attention_mask=attention_mask,
        prefill_fn=prefill_fn,
        token_aligned_inputs=token_aligned_inputs,
        **kwargs,
    )


class AutoSpyreModelForImageTextToText(AutoSpyreModel):
    """Load a multimodal (image-text-to-text) model and prepare BOTH towers.

    Selects the combined two-tower adapter (vision tower + text decoder),
    loads the full VLM via ``AutoModelForImageTextToText``, and prepares both
    for Spyre and attaches a Spyre-aware ``generate`` method for full
    image-to-text decoding.
    """

    _auto_model_cls = AutoModelForImageTextToText  # type: ignore[assignment]
    _module_mapping: dict[type[PretrainedConfig], ModuleType] = (
        IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING
    )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, os.PathLike[str]],
        dtype: torch.dtype | None = None,
        tp_plan: Optional[Union[dict, str]] = None,
        trust_remote_code: bool | None = None,
        direct_to_device: bool = False,
    ):
        module: ModuleType = resolve_adapter_module(
            model_name_or_path,
            mapping=cls._module_mapping,
            trust_remote_code=trust_remote_code,
        )
        model: PreTrainedModel = super().from_pretrained(
            model_name_or_path,
            dtype=dtype,
            tp_plan=tp_plan,
            trust_remote_code=trust_remote_code,
            direct_to_device=direct_to_device,
        )

        def model_generate(
            self: PreTrainedModel,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ):
            return _generate_image_text_to_text(
                module,
                self,
                input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )

        bind_method(model, "generate", model_generate)
        return model
