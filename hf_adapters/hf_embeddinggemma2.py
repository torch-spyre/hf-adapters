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

# CPU Offloading:
# - torch.nn.functional.embedding
# - rope.rotation_lookup
# - rope.vision_rotation_matrices
# - gemma4.vision_patch_embedding
# - gemma4.vision_pooling
# - gemma4.vision_standardization
# - embeddinggemma2.audio_encoder
# - embeddinggemma2.modality_projection
# - embeddinggemma2.multimodal_assembly
# End CPU Offloading

"""EmbeddingGemma 2 multimodal encoder on Spyre.

Reuse Gemma 4's compiled sandwich-norm/QKV/PLE blocks and vision encoder.
EmbeddingGemma's PLE is projection-only, and every text layer is bidirectional
with an inclusive local window. HF retains multimodal placeholder replacement,
vision pooling, audio/video preprocessing, and the public model output. The
audio tower and dynamic input assembly run on CPU; text and vision transformer
blocks run on Spyre. Sentence Transformers retains its pooling/normalization.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
    EmbeddingGemma2Model,
    EmbeddingGemma2RMSNorm,
    EmbeddingGemma2TextModel,
)

from hf_adapters import _gemma_commons, hf_gemma4_vision
from hf_adapters.hf_common import (
    BLOCK_SIZE,
    DEVICE,
    InvFreqShim,
    PrecomputedRotaryEmbedding,
    add_sliding_window_band,
    bind_method,
    embed_text_tokens,
    get_backbone,
    get_model_dtype,
    prefill_embed_forward,
    weak_method,
)

# ST must preserve the adapter-prepared forward, including non-text inputs.
_preserve_prepared_forward = True


def _norm_forward(
    self: EmbeddingGemma2RMSNorm, hidden_states: torch.Tensor
) -> torch.Tensor:
    return _gemma_commons.gemma4_rms_norm(
        hidden_states,
        self.weight if self.with_scale else None,
        self.variance_epsilon,
        weight_in_fp32=True,
    )


def _run_backbone_forward(
    model: torch.nn.Module,
    input_ids: torch.Tensor | None,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    key_caches: list[torch.Tensor],
    value_caches: list[torch.Tensor],
    cache_index: torch.Tensor,
    *,
    inputs_embeds: torch.Tensor | None = None,
    hidden_states: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """EmbeddingGemma backbone: embedding, per-type RoPE/PLE, blocks, projection.

    Padding, positions, global masking, and scratch KV allocation belong to
    the shared prefill driver. This function owns only the model's computation.
    """
    text: EmbeddingGemma2TextModel = get_backbone(model)
    hidden: torch.Tensor
    if inputs_embeds is None:
        assert input_ids is not None
        hidden = embed_text_tokens(model, input_ids, backbone=text)
    else:
        hidden = inputs_embeds.to(DEVICE, dtype=get_model_dtype(text))
    ropes: dict[str, PrecomputedRotaryEmbedding] = getattr(text, "_spyre_rope")
    freqs: dict[str, torch.Tensor] = {
        kind: rope(hidden, position_ids) for kind, rope in ropes.items()
    }
    masks: dict[str, torch.Tensor] = {
        "full_attention": attn_mask,
        "sliding_attention": add_sliding_window_band(
            attn_mask.to("cpu"), text.config.sliding_window
        ).to(DEVICE),
    }
    compiled_ple: Callable[[torch.Tensor], torch.Tensor] = getattr(
        text, "_spyre_compiled_ple"
    )
    per_layer_inputs: torch.Tensor = compiled_ple(hidden)
    blocks: list[Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = (
        getattr(text, "_spyre_compiled_blocks")
    )
    layer_types = text.config.layer_types
    assert layer_types is not None
    for i, (layer, block) in enumerate(zip(text.layers, blocks)):
        if hidden_states is not None:
            hidden_states.append(hidden.to("cpu"))
        hidden, key_caches[i], value_caches[i] = block(
            _gemma_commons.block_state(layer),
            hidden,
            freqs[layer_types[i]],
            masks[layer_types[i]],
            key_caches[i],
            value_caches[i],
            cache_index,
            per_layer_inputs[:, :, i, :].contiguous(),
            None,
        )
        if hidden.device.type == "spyre":
            hidden = hidden.clone()
    if hidden_states is not None:
        hidden_states.append(hidden.to("cpu"))
    compiled_norm: Callable[[torch.Tensor], torch.Tensor] = getattr(
        text, "_spyre_compiled_norm"
    )
    output: torch.Tensor = compiled_norm(hidden)
    return output


class _VisionContext:
    """``model.model`` frontend for the shared Gemma 4 vision adapter.

    The vision tower stores this context, so it holds the parent model weakly:
    a child module with a strong reference to its parent is a reference cycle
    that keeps the model alive until a cyclic ``gc.collect()``.
    """

    def __init__(self, model: EmbeddingGemma2Model) -> None:
        self._model_ref: weakref.ref[EmbeddingGemma2Model] = weakref.ref(model)

    @property
    def model(self) -> EmbeddingGemma2Model:
        model: EmbeddingGemma2Model | None = self._model_ref()
        if model is None:
            raise ReferenceError("EmbeddingGemma 2 vision context outlived its model")
        return model


def _text_forward(
    self: EmbeddingGemma2TextModel,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    output_hidden_states: bool | int | list[int] | None = None,
    output_attentions: bool | None = None,
    **kwargs: Any,
) -> BaseModelOutput:
    """Public text-encoder forward running the compiled prefill backbone."""
    # Bidirectional by default; a caller-supplied ``is_causal`` takes precedence.
    kwargs.setdefault("is_causal", False)
    output: BaseModelOutput = prefill_embed_forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        inputs_embeds,
        output_hidden_states,
        output_attentions,
        run_backbone_forward_fn=_run_backbone_forward,
        **kwargs,
    )
    return output


def _vision_forward(
    self: torch.nn.Module,
    pixel_values: torch.Tensor,
    pixel_position_ids: torch.Tensor,
    return_dict: bool = True,
    **kwargs: Any,
) -> BaseModelOutputWithPooling | tuple[torch.Tensor]:
    del kwargs
    context: Any = self._spyre_context
    h: torch.Tensor = _gemma_commons.prefill_vision_tower(
        context, pixel_values, pixel_position_ids
    )
    return BaseModelOutputWithPooling(last_hidden_state=h) if return_dict else (h,)


def prefill_multimodal(
    model: EmbeddingGemma2Model | EmbeddingGemma2TextModel,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> Any:
    """Keep HF multimodal assembly on CPU, including ST's device-placed inputs."""
    cpu_kwargs: dict[str, Any] = {
        key: value.to("cpu") if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
    }
    native_forward: Callable[..., Any] = getattr(model, "_spyre_native_forward")
    return native_forward(
        input_ids=input_ids.to("cpu") if input_ids is not None else None,
        attention_mask=attention_mask.to("cpu") if attention_mask is not None else None,
        **cpu_kwargs,
    )


def prepare_for_spyre(model: EmbeddingGemma2Model | EmbeddingGemma2TextModel) -> None:
    """Compile text/vision, retaining the HF composite frontend and CPU audio."""
    text: EmbeddingGemma2TextModel = (
        model.language_model if isinstance(model, EmbeddingGemma2Model) else model
    )
    # The shared prefill driver reads the standard causal flag when called
    # directly, including through a composite model's public configuration.
    setattr(model.config, "is_causal", False)
    setattr(text.config, "is_causal", False)
    setattr(EmbeddingGemma2RMSNorm, "forward", _norm_forward)
    rms_norm: Callable[[torch.Tensor, torch.Tensor | None, float], torch.Tensor] = (
        partial(_gemma_commons.gemma4_rms_norm, weight_in_fp32=True)
    )
    compiled_by_spec: dict[Any, Callable[..., Any]] = {}
    compiled_blocks: list[Callable[..., Any]] = []
    kv_shapes: list[tuple[int, int, int]] = []
    layer_types = text.config.layer_types
    assert layer_types is not None
    layers: list[Any] = list(text.layers)
    for i, layer in enumerate(layers):
        attn: Any = layer.self_attn
        head_dim: int = attn.head_dim
        if head_dim % 2 or head_dim // 2 < BLOCK_SIZE:
            raise ValueError(
                f"EmbeddingGemma 2 head_dim={head_dim} is not stick-aligned"
            )
        q_heads: int = attn.q_proj.out_features // head_dim
        kv_heads: int = attn.k_proj.out_features // head_dim
        block = _gemma_commons.Gemma4Block(
            layer, "writer", q_heads, kv_heads, head_dim, False, False
        )
        # EG2 nests the same PLE residual sub-block that Gemma 4 stores flat.
        block.has_ple = True
        block.per_layer_input_gate = layer.ple_block.per_layer_input_gate
        block.per_layer_projection = layer.ple_block.per_layer_projection
        block.post_per_layer_input_norm = layer.ple_block.post_per_layer_input_norm
        text.layers[i] = block
        spec: Any = _gemma_commons.block_spec(
            block, layer_types[i], text.config.sliding_window, None, False
        )
        if spec not in compiled_by_spec:
            compiled_by_spec[spec] = torch.compile(
                _gemma_commons.make_block_forward(spec, rms_norm=rms_norm),
                dynamic=False,
                fullgraph=True,
            )
        compiled_blocks.append(compiled_by_spec[spec])
        kv_shapes.append((kv_heads, head_dim, head_dim))
    setattr(text, "_spyre_kv_shapes", kv_shapes)
    ropes: dict[str, PrecomputedRotaryEmbedding] = {
        kind: PrecomputedRotaryEmbedding(
            InvFreqShim(
                getattr(text.rotary_emb, f"{kind}_inv_freq"),
                getattr(text.rotary_emb, f"{kind}_attention_scaling"),
            )
        )
        for kind in set(layer_types)
    }
    # The load path's set_rope_dtype() and prebuild_rope_cache() find these
    # through the standard ``_spyre_rope`` attribute (mirrored on the
    # composite model below), so their dtype and cache length are set there.
    setattr(text, "_spyre_rope", ropes)
    ple: Any = getattr(text, "ple")
    projection: Any = getattr(text, "embedding_projection")
    # Bind the norm directly so the compiled closure doesn't capture ``text``.
    norm: Any = getattr(text, "norm")

    def project(hidden: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = projection(norm(hidden))
        return output

    setattr(text, "_spyre_compiled_blocks", compiled_blocks)
    setattr(
        text,
        "_spyre_compiled_ple",
        torch.compile(ple, dynamic=False, fullgraph=True),
    )
    # Final norm fused with the 768-wide embedding projection.
    setattr(
        text,
        "_spyre_compiled_norm",
        torch.compile(project, dynamic=False, fullgraph=True),
    )
    bind_method(text, "forward", _text_forward)
    if isinstance(model, EmbeddingGemma2TextModel):
        setattr(model, "_spyre_native_forward", text.forward)
    # HF's device property uses the first parameter. Keep an encoder parameter
    # first so ST's repeated encode() calls retain the Spyre execution device
    # after the CPU frontend is restored. Module names/state keys are preserved.
    text._modules["embed_tokens"] = text._modules.pop("embed_tokens")
    cpu_submodules: list[str] = ["embed_tokens"]
    if isinstance(model, EmbeddingGemma2Model):
        cpu_submodules = ["language_model.embed_tokens", "embed_vision"]
        if model.vision_tower is not None:
            # The shared Gemma4 vision adapter accepts a model.model frontend.
            context: _VisionContext = _VisionContext(model)
            hf_gemma4_vision.prepare_for_spyre(context)
            model.vision_tower._spyre_context = context
            bind_method(model.vision_tower, "forward", _vision_forward)
            model.vision_tower._modules["patch_embedder"] = (
                model.vision_tower._modules.pop("patch_embedder")
            )
            cpu_submodules.extend(
                ["vision_tower.patch_embedder", "vision_tower.pooler"]
            )
        if model.audio_tower is not None:
            cpu_submodules.extend(["audio_tower", "embed_audio"])
        # set_rope_dtype()/prebuild_rope_cache() only inspect the top-level
        # model, so expose the text encoder's RoPE modules there as well.
        setattr(model, "_spyre_rope", ropes)
        setattr(model, "_spyre_kv_shapes", kv_shapes)
        setattr(model, "_spyre_native_forward", weak_method(model, "forward"))
        bind_method(model, "forward", prefill_multimodal)
    setattr(model, "_spyre_cpu_submodules", cpu_submodules)
