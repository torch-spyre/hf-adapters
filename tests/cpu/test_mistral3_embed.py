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

"""Small stock-HF parity tests for the joint bidirectional embedding adapter."""

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import (
    Ministral3Config,
    Mistral3Config,
    Mistral3Model,
    PixtralVisionConfig,
)

from hf_adapters import hf_mistral3, hf_mistral3_embed, hf_mistral3_vision_mm
from hf_adapters.auto_spyre_model import (
    IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
    AutoSpyreModel,
    resolve_adapter_module,
)


def _model(dtype=torch.float32, vision_feature_layer=-1):
    torch.manual_seed(17)
    config = Mistral3Config(
        text_config=Ministral3Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            is_causal=False,
            use_cache=False,
        ),
        vision_config=PixtralVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=64,
            patch_size=14,
            image_size=56,
        ),
        image_token_id=10,
        spatial_merge_size=2,
        vision_feature_layer=vision_feature_layer,
        is_causal=False,
    )
    model = Mistral3Model(config).to(dtype).eval().requires_grad_(False)
    model.set_attn_implementation("sdpa")
    return model


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("modality", ["text", "image", "image_text"])
@pytest.mark.parametrize("padding", ["right", "left", "holes"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_stock_hidden_states(modality, padding, dtype):
    model = _model(dtype)
    ids = torch.tensor([[1, 10, 10, 10, 10, 21, 22, 2], [1, 10, 10, 10, 10, 31, 32, 2]])
    if modality == "image":
        ids = ids[:, :5]
    mask = torch.ones_like(ids)
    if padding == "right":
        mask[1, -1] = 0
    elif padding == "left":
        mask[1, 0] = 0
    else:
        mask[1, 2] = 0
    inputs = {"input_ids": ids, "attention_mask": mask}
    if modality != "text":
        # Distinct image features must land in the corresponding batch row.
        inputs.update(
            pixel_values=torch.randn(2, 3, 56, 56, dtype=dtype),
            image_sizes=torch.tensor([[56, 56], [56, 56]]),
        )
    expected = model(**inputs)
    hf_mistral3_embed.prepare_for_spyre(model)
    actual = model(**inputs)
    _assert_parity(actual.last_hidden_state, expected.last_hidden_state)
    if modality != "text":
        for actual_image, expected_image in zip(
            actual.image_outputs.pooler_output,
            expected.image_outputs.pooler_output,
            strict=True,
        ):
            _assert_parity(actual_image, expected_image)
    assert actual.last_hidden_state.shape[:2] == ids.shape
    assert torch.isfinite(actual.last_hidden_state).all()


def _assert_parity(actual, expected):
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    if actual.dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    else:
        cosine = torch.nn.functional.cosine_similarity(
            actual.float(), expected.float(), dim=-1
        )
        assert cosine.min() >= 0.999


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("feature_layer", [-1, -2, [-1]])
@torch.inference_mode()
def test_packed_different_size_images(feature_layer):
    model = _model(vision_feature_layer=feature_layer)
    # Two differently sized images in one sequence exercise packed attention,
    # feature selection, spatial merging, and interleaved placeholder scatter.
    inputs = {
        "input_ids": torch.tensor([[1, 10, 10, 10, 10, 31, 10, 10, 2]]),
        "pixel_values": torch.randn(2, 3, 56, 56),
        "image_sizes": torch.tensor([[56, 56], [28, 56]]),
    }
    expected = model(**inputs)
    hf_mistral3_embed.prepare_for_spyre(model)
    actual = model(**inputs)
    _assert_parity(actual.last_hidden_state, expected.last_hidden_state)
    for actual_image, expected_image in zip(
        actual.image_outputs.pooler_output,
        expected.image_outputs.pooler_output,
        strict=True,
    ):
        _assert_parity(actual_image, expected_image)


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("selection", [False, True, -1, -2, [0], [-2, -1], []])
@torch.inference_mode()
def test_vision_hidden_state_selection(monkeypatch, selection):
    model = _model()
    pixels = torch.randn(2, 3, 56, 56)
    sizes = torch.tensor([[56, 56], [28, 56]])
    expected = model.vision_tower(
        pixels, image_sizes=sizes, output_hidden_states=selection, return_dict=True
    )
    hf_mistral3_embed.prepare_for_spyre(model)
    cpu = torch.Tensor.cpu
    copied_states = []

    def count_state_copies(tensor, *args, **kwargs):
        if (
            tensor.ndim == 3
            and tensor.shape[-1] == model.config.vision_config.hidden_size
        ):
            copied_states.append(tensor.shape)
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", count_state_copies)
    actual = model.vision_tower(
        pixels, image_sizes=sizes, output_hidden_states=selection, return_dict=True
    )
    _assert_parity(actual.last_hidden_state, expected.last_hidden_state)
    if expected.hidden_states is None:
        assert actual.hidden_states is None
        assert len(copied_states) == 1
    else:
        assert len(actual.hidden_states) == len(expected.hidden_states)
        for actual_state, expected_state in zip(
            actual.hidden_states, expected.hidden_states
        ):
            if expected_state is None:
                assert actual_state is None
            else:
                _assert_parity(actual_state, expected_state)
        # The final state is always returned and must not be transferred twice.
        assert len(copied_states) == 1 + sum(
            state is not None for state in expected.hidden_states[:-1]
        )
        if actual.hidden_states[-1] is not None:
            assert actual.hidden_states[-1] is actual.last_hidden_state


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("return_dict", [False, True])
@torch.inference_mode()
def test_return_defaults(return_dict):
    model = _model()
    hf_mistral3_embed.prepare_for_spyre(model)
    for module, inputs in [
        (model, {"input_ids": torch.tensor([[1, 12, 2]])}),
        (model.language_model, {"input_ids": torch.tensor([[1, 12, 2]])}),
        (
            model.vision_tower,
            {
                "pixel_values": torch.randn(1, 3, 56, 56),
                "image_sizes": torch.tensor([[56, 56]]),
            },
        ),
    ]:
        module.config.return_dict = return_dict
        assert isinstance(module(**inputs, return_dict=None), tuple) is (
            not return_dict
        )


@torch.inference_mode()
def test_fullgraph_capture(monkeypatch):
    compile_fn = torch.compile

    def capture(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
        return compile_fn(function, backend="eager", dynamic=False, fullgraph=True)

    monkeypatch.setattr(torch, "compile", capture)
    model = _model()
    inputs = {
        "input_ids": torch.tensor([[1, 10, 10, 10, 10, 2]]),
        "pixel_values": torch.randn(1, 3, 56, 56),
        "image_sizes": torch.tensor([[56, 56]]),
    }
    expected = model(**inputs).last_hidden_state
    hf_mistral3_embed.prepare_for_spyre(model)
    _assert_parity(model(**inputs).last_hidden_state, expected)


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("image", [False, True])
@torch.inference_mode()
def test_sentence_transformers_multimodal_dispatch(monkeypatch, image):
    """ST must preserve the prepared forward, media kwargs, and public outputs."""
    from types import SimpleNamespace

    import hf_adapters.st_backend as backend

    model = _model()
    inputs = {"input_ids": torch.tensor([[1, 10, 10, 10, 10, 2]])}
    if image:
        inputs.update(
            pixel_values=torch.randn(1, 3, 56, 56), image_sizes=torch.tensor([[56, 56]])
        )
    expected = model(**inputs).last_hidden_state
    hf_mistral3_embed.prepare_for_spyre(model)
    prepared_forward = model.forward
    monkeypatch.setattr(
        backend.AutoSpyreModel, "from_pretrained", lambda *args, **kwargs: model
    )
    monkeypatch.setattr(
        backend, "resolve_adapter_module", lambda *args, **kwargs: hf_mistral3_embed
    )
    loaded = backend._spyre_load_model(
        SimpleNamespace(forward=lambda features: features),
        "unused",
        "feature-extraction",
        model.config,
        "spyre",
        False,
    )
    assert loaded.forward is prepared_forward
    _assert_parity(loaded(**inputs).last_hidden_state, expected)
    tuple_output = loaded(**inputs, return_dict=False)
    assert isinstance(tuple_output, tuple)
    _assert_parity(tuple_output[0], expected)


def test_cpu_helpers_preserved_during_load(monkeypatch):
    from itertools import chain

    import hf_adapters.hf_common as common

    model = _model()
    expected = {name: buffer.clone() for name, buffer in model.named_buffers()}

    def move_to_meta(model, dtype):
        model.to(device="meta", dtype=dtype)

    monkeypatch.setattr(common, "_move_to_spyre_with_layout", move_to_meta)
    common.move_model_to_spyre(model, hf_mistral3_embed, torch.bfloat16)
    assert model.language_model.layers[0].self_attn.q_proj.weight.device.type == "meta"
    assert (
        model.vision_tower.transformer.layers[0].attention.q_proj.weight.device.type
        == "meta"
    )
    for path in model._spyre_cpu_submodules:
        helper = model.get_submodule(path)
        assert all(
            t.device.type == "cpu" for t in chain(helper.parameters(), helper.buffers())
        )
        for name, buffer in helper.named_buffers():
            torch.testing.assert_close(
                buffer, expected[f"{path}.{name}"], rtol=0, atol=0
            )


@pytest.mark.slow
@pytest.mark.model_harness("multimodal_embedding")
@pytest.mark.parametrize("model_path", ["nvidia/Nemotron-3.5-Embed-1B-BF16"])
def test_sentence_transformers_checkpoint(monkeypatch, model_path):
    from importlib import import_module

    from sentence_transformers import SentenceTransformer

    harness = import_module("tests.spyre.test_sentence_transformers_multimodal_spyre")

    def load_on_cpu(*args, **kwargs):
        kwargs["device"] = "cpu"
        return SentenceTransformer(*args, **kwargs)

    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    monkeypatch.setattr(harness, "SentenceTransformer", load_on_cpu)
    harness.test_sentence_transformers_multimodal_backend(model_path)


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_position_scaling_and_inputs_embeds(dtype):
    model = _model(dtype)
    embeds = model.get_input_embeddings()(
        torch.tensor([[1, 12, 13, 2], [1, 21, 22, 2]])
    )
    positions = torch.tensor([[16383, 16384, 32768, 32769], [0, 1, 2, 3]])
    expected = model(inputs_embeds=embeds, position_ids=positions).last_hidden_state
    hf_mistral3_embed.prepare_for_spyre(model)
    actual = model(inputs_embeds=embeds, position_ids=positions).last_hidden_state
    _assert_parity(actual, expected)


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
@torch.inference_mode()
def test_packed_decision_attention(backend):
    """Two questions share a prefix but cannot directly read each other."""
    text = _model().language_model
    text.set_attn_implementation(backend)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    positions = torch.tensor([[0, 1, 2, 3, 2, 3, 4]])
    segments = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    visible = (segments[:, None] == segments[None, :]) | (segments[None, :] == 0)
    mask = visible[None, None]
    if backend == "eager":
        mask = torch.zeros(mask.shape).masked_fill_(~mask, -torch.inf)
    inputs = {"input_ids": ids, "position_ids": positions, "attention_mask": mask}
    expected = text(**inputs).last_hidden_state
    hf_mistral3_embed.prepare_bidirectional_text(text)
    _assert_parity(text(**inputs).last_hidden_state, expected)


@pytest.mark.usefixtures("force_eager")
@torch.inference_mode()
def test_bidirectional_attention_and_image_validation():
    model = _model()
    hf_mistral3_embed.prepare_for_spyre(model)
    ids = torch.tensor([[1, 12, 13, 2]])
    original = model(input_ids=ids).last_hidden_state
    changed = ids.clone()
    changed[0, -1] = 27
    assert not torch.allclose(
        original[:, 0], model(input_ids=changed).last_hidden_state[:, 0]
    )
    with pytest.raises(ValueError, match="Image features and image tokens"):
        model(
            input_ids=ids,
            pixel_values=torch.randn(1, 3, 56, 56),
            image_sizes=torch.tensor([[56, 56]]),
        )
    with pytest.raises(ValueError, match="at least one unmasked"):
        model(input_ids=ids, attention_mask=torch.zeros_like(ids))
    with pytest.raises(ValueError, match="KV caching"):
        model(input_ids=ids, use_cache=True)


@pytest.mark.parametrize("flag", ["output_hidden_states", "output_attentions"])
def test_intermediate_text_outputs_rejected(flag):
    model = _model()
    hf_mistral3_embed.prepare_for_spyre(model)
    with pytest.raises(ValueError, match="final token states"):
        model(input_ids=torch.tensor([[1, 12, 2]]), **{flag: True})


def test_sliding_window_rejected():
    model = _model()
    model.language_model.config.sliding_window = 128
    with pytest.raises(ValueError, match="full attention"):
        hf_mistral3_embed.prepare_for_spyre(model)


@pytest.mark.usefixtures("force_eager")
@torch.inference_mode()
def test_auto_loading_and_dispatch(tmp_path):
    model = _model()
    inputs = {"input_ids": torch.tensor([[1, 12, 2]])}
    expected = model(**inputs).last_hidden_state
    model.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_mistral3_embed
    actual_model = AutoSpyreModel.from_pretrained(tmp_path, dtype=torch.float32)
    assert isinstance(actual_model, Mistral3Model)
    torch.testing.assert_close(
        actual_model(**inputs).last_hidden_state, expected, atol=2e-5, rtol=2e-5
    )

    causal_config = copy.deepcopy(model.config)
    causal_config.text_config.is_causal = True
    causal_config.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_mistral3
    assert (
        resolve_adapter_module(
            tmp_path, mapping=IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING
        )
        is hf_mistral3_vision_mm
    )
