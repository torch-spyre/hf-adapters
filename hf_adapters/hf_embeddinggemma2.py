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

"""EmbeddingGemma 2 multimodal encoder on Spyre.

Reuse Gemma 4's compiled sandwich-norm/QKV/PLE blocks and vision encoder.
EmbeddingGemma's PLE is projection-only, and every text layer is bidirectional
with an inclusive local window. HF retains multimodal placeholder replacement,
vision pooling, audio/video preprocessing, and the public model output. The
audio tower and dynamic input assembly run on CPU; text and vision transformer
blocks run on Spyre. Sentence Transformers retains its pooling/normalization.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput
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
    allocate_kv_caches,
    get_model_dtype,
    make_cache_index,
)

# ST must preserve the adapter-prepared forward, including non-text inputs.
_preserve_prepared_forward = True


def _rms_norm(
    hidden: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    x = hidden.float()
    variance: torch.Tensor = (x * x).mean(-1, keepdim=True) + eps
    inverse: torch.Tensor = (
        torch.rsqrt(variance) if hidden.device.type == "spyre" else variance.pow(-0.5)
    )
    normalized: torch.Tensor = x * inverse
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(hidden.dtype)


def _norm_forward(
    self: EmbeddingGemma2RMSNorm, hidden_states: torch.Tensor
) -> torch.Tensor:
    return _rms_norm(hidden_states, self.weight if self.with_scale else None, self.eps)


def _text_forward(
    self: EmbeddingGemma2TextModel,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    return_dict: bool | None = None,
    output_hidden_states: bool | None = None,
    output_attentions: bool | None = None,
    **kwargs: Any,
) -> BaseModelOutput | tuple[Any, ...]:
    """Run a fresh bidirectional encoder pass, preserving arbitrary padding."""
    del kwargs
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")
    if output_attentions:
        raise ValueError("EmbeddingGemma 2 on Spyre does not return attention weights")
    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = self.embed_tokens(input_ids.to("cpu"))
    batch_size, seq_len = inputs_embeds.shape[:2]
    if seq_len == 0:
        raise ValueError("EmbeddingGemma 2 requires at least one input token")
    padded_len: int = math.ceil(seq_len / BLOCK_SIZE) * BLOCK_SIZE
    dtype: torch.dtype = get_model_dtype(self)
    h: torch.Tensor = F.pad(
        inputs_embeds.to("cpu", dtype=dtype), (0, 0, 0, padded_len - seq_len)
    ).to(DEVICE)
    if attention_mask is None:
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, seq_len):
        raise ValueError("attention_mask must match the input [batch, sequence] shape")
    valid: torch.Tensor = F.pad(
        attention_mask.to("cpu", dtype=torch.bool), (0, padded_len - seq_len)
    )
    if not valid.any(dim=1).all():
        raise ValueError("Every input row must contain at least one unmasked token")
    full_mask = torch.zeros(batch_size, 1, padded_len, padded_len, dtype=dtype)
    full_mask.masked_fill_(~valid[:, None, None, :], -torch.inf)
    masks: dict[str, torch.Tensor] = {
        "full_attention": full_mask.to(DEVICE),
        "sliding_attention": add_sliding_window_band(
            full_mask, self.config.sliding_window
        ).to(DEVICE),
    }
    if position_ids is None:
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    positions: torch.Tensor = F.pad(
        position_ids.to("cpu"), (0, padded_len - seq_len)
    ).to(DEVICE)
    ropes: dict[str, PrecomputedRotaryEmbedding] = getattr(self, "_spyre_rope")
    freqs: dict[str, torch.Tensor] = {
        kind: rope(h, positions) for kind, rope in ropes.items()
    }
    compiled_ple: Callable[[torch.Tensor], torch.Tensor] = getattr(
        self, "_spyre_compiled_ple"
    )
    per_layer_inputs: torch.Tensor = compiled_ple(h)
    key_caches: list[torch.Tensor]
    value_caches: list[torch.Tensor]
    key_caches, value_caches = allocate_kv_caches(
        self, batch_size, padded_len, dtype, device=DEVICE
    )
    cache_index: torch.Tensor = make_cache_index(0, padded_len, device=DEVICE)
    hidden_states: list[torch.Tensor] = []
    record_hidden: bool = (
        bool(self.config.output_hidden_states)
        if output_hidden_states is None
        else output_hidden_states
    )
    blocks: list[Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = (
        getattr(self, "_spyre_compiled_blocks")
    )
    layer_types = self.config.layer_types
    assert layer_types is not None
    for i, (layer, block) in enumerate(zip(self.layers, blocks)):
        if record_hidden:
            hidden_states.append(h[:, :seq_len].to("cpu"))
        h, key_caches[i], value_caches[i] = block(
            _gemma_commons.block_state(layer),
            h,
            freqs[layer_types[i]],
            masks[layer_types[i]],
            key_caches[i],
            value_caches[i],
            cache_index,
            per_layer_inputs[:, :, i, :].contiguous(),
            None,
        )
    compiled_norm: Callable[[torch.Tensor], torch.Tensor] = getattr(
        self, "_spyre_compiled_norm"
    )
    h = compiled_norm(h)[:, :seq_len].to("cpu")
    if record_hidden:
        hidden_states.append(h)
    output = BaseModelOutput(
        last_hidden_state=h,
        hidden_states=tuple(hidden_states) if record_hidden else None,
    )
    if return_dict is False or (return_dict is None and not self.config.return_dict):
        return output.to_tuple()
    return output


def _vision_forward(
    self: torch.nn.Module,
    pixel_values: torch.Tensor,
    pixel_position_ids: torch.Tensor,
    return_dict: bool = True,
    **kwargs: Any,
) -> BaseModelOutput | tuple[torch.Tensor]:
    del kwargs
    context: Any = self._spyre_context
    h: torch.Tensor = _gemma_commons.prefill_vision_tower(
        context, pixel_values, pixel_position_ids
    )
    return BaseModelOutput(last_hidden_state=h) if return_dict else (h,)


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
    setattr(EmbeddingGemma2RMSNorm, "forward", _norm_forward)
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
                _gemma_commons._make_block_forward(spec, rms_norm=_rms_norm),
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

    def project(hidden: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = projection(text.norm(hidden))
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
    text.forward = types.MethodType(_text_forward, text)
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
            context: Any = types.SimpleNamespace(model=model)
            hf_gemma4_vision.prepare_for_spyre(context)
            model.vision_tower._spyre_context = context
            model.vision_tower.forward = types.MethodType(
                _vision_forward, model.vision_tower
            )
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
        model._spyre_native_forward = model.forward
        model.forward = types.MethodType(prefill_multimodal, model)
    setattr(model, "_spyre_cpu_submodules", cpu_submodules)
