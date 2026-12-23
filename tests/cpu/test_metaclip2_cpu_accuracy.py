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

"""CPU equivalence of the MetaCLIP 2 adapter against stock HF.

Tiny random configs reproduce the released checkpoints' Spyre-relevant shapes:
64-wide text heads, 80-wide vision heads (huge/giant pad 80/104 to 128), a
quick-GELU variant, non-stick-aligned MLPs, and patch counts that need
sequence padding. ``torch.compile`` is replaced by eager execution and the CPU
lane patches ``DEVICE`` to CPU, so the compiled-block path runs on the host.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import (
    CLIPConfig,
    CLIPModel,
    MetaClip2Config,
    MetaClip2Model,
    MetaClip2TextModel,
    MetaClip2TextModelWithProjection,
    MetaClip2VisionModel,
    MetaClip2VisionModelWithProjection,
)
from transformers.configuration_utils import PretrainedConfig

from hf_adapters import hf_clip, hf_metaclip2
from hf_adapters._adapter_registry import resolve_adapter_for_config
from hf_adapters.auto_spyre_model import (
    CONFIG_TO_ADAPTER_MODULE_MAPPING,
    dtype_for_model_path,
)

_VOCAB: int = 99
_EOS: int = 2


def _eager_compile(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    del kwargs
    return fn


@pytest.fixture(autouse=True)
def eager_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)


def _config(hidden_act: str = "gelu") -> MetaClip2Config:
    text: dict[str, Any] = {
        "vocab_size": _VOCAB,
        "hidden_size": 128,
        "intermediate_size": 200,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "max_position_embeddings": 77,
        "hidden_act": hidden_act,
        "eos_token_id": _EOS,
        "bos_token_id": 0,
        "pad_token_id": 1,
    }
    vision: dict[str, Any] = {
        "hidden_size": 160,
        "intermediate_size": 320,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "image_size": 28,
        "patch_size": 14,
        "hidden_act": hidden_act,
    }
    return MetaClip2Config(text_config=text, vision_config=vision, projection_dim=96)


def _text_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """Two rows: a full-length row and a right-padded row, EOS before padding."""
    generator: torch.Generator = torch.Generator().manual_seed(3)
    ids: torch.Tensor = torch.randint(3, _VOCAB, (2, 11), generator=generator)
    ids[0, -1] = _EOS
    ids[1, 6] = _EOS
    ids[1, 7:] = 1
    mask: torch.Tensor = torch.ones_like(ids)
    mask[1, 7:] = 0
    return ids, mask


def _pixels(batch: int = 2) -> torch.Tensor:
    generator: torch.Generator = torch.Generator().manual_seed(5)
    return torch.randn(batch, 3, 28, 28, generator=generator)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize(
    "family", ["metaclip2-gelu", "metaclip2-quick_gelu", "clip-quick_gelu"]
)
def test_dual_encoder_matches_hf(family: str) -> None:
    """MetaCLIP 2, and CLIP through the shared ``prepare_clip_family`` path."""
    torch.manual_seed(0)
    name, hidden_act = family.split("-")
    config: MetaClip2Config = _config(hidden_act)
    model: MetaClip2Model | CLIPModel
    prepare: Callable[[torch.nn.Module], None]
    if name == "clip":
        model = CLIPModel(CLIPConfig(**config.to_dict())).eval()
        prepare = hf_clip.prepare_for_spyre
    else:
        model = MetaClip2Model(config).eval()
        prepare = hf_metaclip2.prepare_for_spyre
    ids, mask = _text_inputs()
    pixels: torch.Tensor = _pixels()
    with torch.inference_mode():
        expected_text: torch.Tensor = model.get_text_features(
            input_ids=ids, attention_mask=mask
        ).pooler_output
        expected_image: torch.Tensor = model.get_image_features(
            pixel_values=pixels
        ).pooler_output
        expected = model(input_ids=ids, attention_mask=mask, pixel_values=pixels)

        prepare(model)
        # Preparation must be idempotent (ST and AutoSpyreModel may both call it).
        prepare(model)

        actual_text: torch.Tensor = model.get_text_features(
            input_ids=ids, attention_mask=mask
        ).pooler_output
        actual_image: torch.Tensor = model.get_image_features(
            pixel_values=pixels
        ).pooler_output
        actual = model(input_ids=ids, attention_mask=mask, pixel_values=pixels)

    _assert_close(actual_text, expected_text)
    _assert_close(actual_image, expected_image)
    _assert_close(actual.text_embeds, expected.text_embeds)
    _assert_close(actual.image_embeds, expected.image_embeds)
    _assert_close(actual.logits_per_image, expected.logits_per_image)
    # Real (unpadded) token states also match, including the causal text mask.
    _assert_close(
        actual.text_model_output.last_hidden_state[mask.bool()],
        expected.text_model_output.last_hidden_state[mask.bool()],
    )
    assert model._spyre_cpu_submodules == [
        "text_projection",
        "visual_projection",
        "text_model.embeddings",
        "text_model.final_layer_norm",
        "vision_model.embeddings",
        "vision_model.pre_layrnorm",
        "vision_model.post_layernorm",
    ]


def test_heads_and_mlp_are_stick_padded() -> None:
    model: MetaClip2Model = MetaClip2Model(_config()).eval()
    hf_metaclip2.prepare_for_spyre(model)
    assert model.text_model.encoder._spyre_head_dim == 64
    # Vision head_dim 80 (as in the huge checkpoints) pads to two sticks.
    assert model.vision_model.encoder._spyre_head_dim == 128
    text_fc1: torch.nn.Linear = model.text_model.encoder.layers[0].mlp.fc1
    vision_fc1: torch.nn.Linear = model.vision_model.encoder.layers[0].mlp.fc1
    assert text_fc1.out_features == 256
    assert vision_fc1.out_features == 320


@pytest.mark.parametrize(
    "model_cls",
    [
        MetaClip2TextModel,
        MetaClip2TextModelWithProjection,
        MetaClip2VisionModel,
        MetaClip2VisionModelWithProjection,
    ],
)
def test_single_tower_models_match_hf(model_cls: type[torch.nn.Module]) -> None:
    torch.manual_seed(1)
    full: MetaClip2Config = _config()
    is_text: bool = model_cls in (MetaClip2TextModel, MetaClip2TextModelWithProjection)
    tower_config: PretrainedConfig = full.text_config if is_text else full.vision_config
    tower_config.projection_dim = full.projection_dim
    model: torch.nn.Module = model_cls(tower_config).eval()
    ids, mask = _text_inputs()
    inputs: dict[str, torch.Tensor] = (
        {"input_ids": ids, "attention_mask": mask}
        if is_text
        else {"pixel_values": _pixels()}
    )
    with torch.inference_mode():
        expected: Any = model(**inputs)
        hf_metaclip2.prepare_for_spyre(model)
        actual: Any = model(**inputs)
    for key in expected.keys():
        value: Any = expected[key]
        if isinstance(value, torch.Tensor):
            if key == "last_hidden_state" and is_text:
                _assert_close(actual[key][mask.bool()], value[mask.bool()])
            else:
                _assert_close(actual[key], value)
    if model_cls in (MetaClip2TextModel, MetaClip2VisionModel):
        assert len(model._spyre_compiled_blocks) == 2


def test_rejects_other_families() -> None:
    clip: CLIPModel = CLIPModel(
        CLIPConfig(
            text_config={
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
            },
            vision_config={
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "image_size": 28,
                "patch_size": 14,
            },
        )
    )
    with pytest.raises(ValueError, match="MetaCLIP 2"):
        hf_metaclip2.prepare_for_spyre(clip)
    with pytest.raises(ValueError, match="CLIP"):
        hf_clip.prepare_for_spyre(MetaClip2Model(_config()))


def test_config_routes_to_metaclip2_adapter() -> None:
    assert CONFIG_TO_ADAPTER_MODULE_MAPPING[MetaClip2Config] is hf_metaclip2
    config: MetaClip2Config = _config()
    # Released checkpoints report either spelling; dispatch is by config class.
    for architecture in ("MetaClip2Model", "MetaCLIP2Model"):
        config.architectures = [architecture]
        assert resolve_adapter_for_config(config) is hf_metaclip2
    # The ST backend keeps native dual-encoder forwards for this adapter.
    model: MetaClip2Model = MetaClip2Model(_config())
    assert callable(getattr(model, "get_text_features", None))
    assert callable(getattr(model, "get_image_features", None))
    assert hf_metaclip2._is_encoder_only
    assert hf_metaclip2.SPYRE_DIMENSION_CONFIGS == ("text_config", "vision_config")


def test_checkpoint_dimensions_are_accepted() -> None:
    """Dimension validation passes for every released MetaCLIP 2 geometry."""
    from hf_adapters.hf_common import assert_spyre_dimensions

    # (text hidden, text heads, text MLP, vision hidden, vision heads, vision MLP)
    geometries: list[tuple[int, int, int, int, int, int]] = [
        (384, 6, 1536, 384, 6, 1536),  # s16
        (512, 8, 2048, 512, 8, 2048),  # m16
        (512, 8, 2048, 768, 12, 3072),  # b16 / b32
        (768, 12, 3072, 1024, 16, 4096),  # l14
        (1024, 16, 4096, 1280, 16, 5120),  # huge
        (1280, 20, 5120, 1664, 16, 8192),  # giant
    ]
    for th, tn, tf, vh, vn, vf in geometries:
        config: MetaClip2Config = MetaClip2Config(
            text_config={
                "hidden_size": th,
                "num_attention_heads": tn,
                "intermediate_size": tf,
            },
            vision_config={
                "hidden_size": vh,
                "num_attention_heads": vn,
                "intermediate_size": vf,
            },
        )
        assert_spyre_dimensions(
            config,
            model_name=f"metaclip2-{th}-{vh}",
            config_names=hf_metaclip2.SPYRE_DIMENSION_CONFIGS,
            padded_dimensions=hf_metaclip2.SPYRE_PADDED_DIMENSIONS,
        )


@pytest.mark.slow
@pytest.mark.model_harness("multimodal_embedding")
@pytest.mark.parametrize("model_path", ["facebook/metaclip-2-worldwide-s16"])
def test_sentence_transformers_checkpoint(
    monkeypatch: pytest.MonkeyPatch, model_path: str
) -> None:
    """Run the device suite's ST harness on CPU against the released checkpoint."""
    from importlib import import_module

    from sentence_transformers import SentenceTransformer

    harness: Any = import_module(
        "tests.spyre.test_sentence_transformers_multimodal_spyre"
    )

    def load_on_cpu(*args: Any, **kwargs: Any) -> SentenceTransformer:
        kwargs["device"] = "cpu"
        return SentenceTransformer(*args, **kwargs)

    def cpu_dtype(path: str, target_device: str | torch.device) -> torch.dtype:
        # The CPU lane loads ``backend="spyre"`` at the CPU dtype (float32 for
        # these checkpoints), not the float16 that Spyre itself would use.
        del target_device
        return dtype_for_model_path(path, target_device="cpu")

    monkeypatch.setattr(harness, "SentenceTransformer", load_on_cpu)
    monkeypatch.setattr(harness, "dtype_for_model_path", cpu_dtype)
    harness.test_sentence_transformers_multimodal_backend(model_path)
