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

"""CPU equivalence against stock HF for EG2's encoder and multimodal frontend."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import (
    EmbeddingGemma2Config,
    EmbeddingGemma2TextConfig,
    Gemma4TextConfig,
)
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
    EmbeddingGemma2Model,
    EmbeddingGemma2RMSNorm,
    EmbeddingGemma2TextModel,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextModel

from hf_adapters import _gemma_commons, hf_embeddinggemma2, hf_gemma4
from hf_adapters.auto_spyre_model import CONFIG_TO_ADAPTER_MODULE_MAPPING
from hf_adapters.hf_common import (
    SpyreUnsupportedFeatureError,
    prefill_embed,
    set_rope_dtype,
)


@pytest.fixture(autouse=True)
def restore_rmsnorm(monkeypatch: pytest.MonkeyPatch) -> None:
    # Preparation patches the HF class globally; restore it after each test so
    # every reference (including the real checkpoint) starts with stock HF.
    monkeypatch.setattr(
        EmbeddingGemma2RMSNorm, "forward", EmbeddingGemma2RMSNorm.forward
    )
    monkeypatch.setattr(Gemma4RMSNorm, "forward", Gemma4RMSNorm.forward)


def _eager_compile(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    del kwargs
    return fn


def _config() -> EmbeddingGemma2TextConfig:
    return EmbeddingGemma2TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        global_head_dim=256,
        hidden_size_per_layer_input=64,
        embedding_dim=64,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=256,
    )


def _multimodal_config() -> EmbeddingGemma2Config:
    return EmbeddingGemma2Config(
        text_config=_config().to_dict(),
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "global_head_dim": 64,
            "patch_size": 2,
            "pooling_kernel_size": 2,
            "position_embedding_size": 32,
            "default_output_length": 4,
            "standardize": False,
        },
        audio_config=None,
        image_token_id=129,
        audio_token_id=130,
        video_token_id=131,
    )


def _image_inputs() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[2, 129, 129, 129, 129, 7, 1]]),
        "attention_mask": torch.ones(1, 7, dtype=torch.long),
        "pixel_values": torch.randn(1, 16, 12),
        "image_position_ids": torch.tensor(
            [[[x, y] for y in range(4) for x in range(4)]]
        ),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", ["right", "left", "holes"])
def test_text_matches_hf(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, padding: str
) -> None:
    torch.manual_seed(17)
    monkeypatch.setattr(torch, "compile", _eager_compile)
    model = EmbeddingGemma2TextModel(_config()).to(dtype).eval()
    ids = torch.randint(3, 128, (2, 13))
    mask = torch.ones_like(ids)
    if padding == "right":
        mask[1, 9:] = 0
    elif padding == "left":
        mask[1, :4] = 0
    else:
        mask[1, 3:6] = 0
    positions = torch.arange(5, 18).unsqueeze(0)
    with torch.inference_mode():
        expected = model(
            ids, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, dtype)
        actual = model(
            ids, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        torch.testing.assert_close(
            hf_embeddinggemma2.prefill_multimodal(
                model, input_ids=ids, attention_mask=mask, position_ids=positions
            ).last_hidden_state,
            actual,
        )
        cosine = F.cosine_similarity(actual.float(), expected.float(), dim=-1)
        # BF16 matmul RoPE and CPU SDPA round differently from HF's elementwise
        # RoPE. Use the embedding suite's bound; FP32 also has a strict allclose.
        threshold: float = 0.99 if dtype == torch.bfloat16 else 0.999
        assert cosine[mask.bool()].min() > threshold
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        # Each forward allocates fresh scratch KV state; reuse must be identical.
        torch.testing.assert_close(
            model(ids, attention_mask=mask, position_ids=positions).last_hidden_state,
            actual,
        )


@pytest.mark.parametrize("modality", ["image", "video"])
def test_multimodal_matches_hf(monkeypatch: pytest.MonkeyPatch, modality: str) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(23)
    cfg = _multimodal_config()
    model = EmbeddingGemma2Model(cfg).eval()
    inputs = _image_inputs()
    if modality == "video":
        inputs["input_ids"][
            inputs["input_ids"] == cfg.image_token_id
        ] = cfg.video_token_id
        inputs["pixel_values_videos"] = inputs.pop("pixel_values")
        inputs["video_position_ids"] = inputs.pop("image_position_ids")
        inputs["num_frames_per_video"] = torch.tensor([1])
    feature_inputs: dict[str, torch.Tensor] = {
        key: value
        for key, value in inputs.items()
        if key not in ("input_ids", "attention_mask")
    }
    get_features: Callable[..., Any] = (
        model.get_video_features if modality == "video" else model.get_image_features
    )
    with torch.inference_mode():
        expected_features: Any = get_features(**feature_inputs, return_dict=True)
        expected = model(**inputs)
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        actual = model(**inputs)
        actual_features: Any = get_features(**feature_inputs, return_dict=True)
        torch.testing.assert_close(
            actual.last_hidden_state, expected.last_hidden_state, atol=3e-6, rtol=3e-5
        )
        # HF 5.26 omits video_outputs from the composite forward result.
        # Compare the feature API's real tensors rather than two None fields.
        assert expected_features.last_hidden_state is not None
        assert actual_features.last_hidden_state is not None
        assert expected_features.pooler_output is not None
        assert actual_features.pooler_output is not None
        torch.testing.assert_close(
            actual_features.last_hidden_state,
            expected_features.last_hidden_state,
            atol=3e-6,
            rtol=3e-5,
        )
        torch.testing.assert_close(
            actual_features.pooler_output,
            expected_features.pooler_output,
            atol=3e-6,
            rtol=3e-5,
        )


def test_auto_registration() -> None:
    assert CONFIG_TO_ADAPTER_MODULE_MAPPING[EmbeddingGemma2Config] is hf_embeddinggemma2
    assert (
        CONFIG_TO_ADAPTER_MODULE_MAPPING[EmbeddingGemma2TextConfig]
        is hf_embeddinggemma2
    )


@pytest.mark.parametrize("use_embeds", [False, True])
@pytest.mark.parametrize("selection", [True, [0, -1], 1])
def test_shared_prefill_outputs(
    monkeypatch: pytest.MonkeyPatch,
    use_embeds: bool,
    selection: bool | list[int] | int,
) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(47)
    model = EmbeddingGemma2TextModel(_config()).eval()
    ids = torch.randint(3, 128, (2, 13))
    positions = torch.arange(5, 18).unsqueeze(0)
    kwargs: dict[str, Any] = {
        "position_ids": positions,
        "output_hidden_states": selection,
        "return_dict": False,
    }
    with torch.inference_mode():
        if use_embeds:
            kwargs["inputs_embeds"] = model.embed_tokens(ids)
        else:
            kwargs["input_ids"] = ids
        expected = model(**kwargs)
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        torch.testing.assert_close(model(**kwargs), expected, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("composite", [False, True])
def test_direct_shared_prefill(
    monkeypatch: pytest.MonkeyPatch, composite: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(53)
    model: EmbeddingGemma2Model | EmbeddingGemma2TextModel = (
        EmbeddingGemma2Model(
            EmbeddingGemma2Config(
                text_config=_config().to_dict(), vision_config=None, audio_config=None
            )
        )
        if composite
        else EmbeddingGemma2TextModel(_config())
    )
    model.eval()
    ids = torch.randint(3, 128, (2, 13))
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask).last_hidden_state
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        actual: torch.Tensor = prefill_embed(
            hf_embeddinggemma2._run_backbone_forward,
            model,
            ids,
            mask,
        )
        # Block padding and matmul RoPE change FP32 reduction rounding.
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)
        # The original HF rotary API remains available; it is not patched to
        # return a different representation for the compiled executor.
        text: EmbeddingGemma2TextModel = (
            model.language_model if isinstance(model, EmbeddingGemma2Model) else model
        )
        cos, sin = text.rotary_emb(
            text.embed_tokens(ids), torch.arange(13).unsqueeze(0), "full_attention"
        )
        assert cos.shape == sin.shape == (1, 13, 256)


def test_shared_forward_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(53)
    model = EmbeddingGemma2TextModel(_config()).eval()
    model.config.output_hidden_states = [0, -1]
    model.config.return_dict = False
    ids = torch.randint(3, 128, (1, 13))
    with torch.inference_mode():
        expected = model(ids)
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        torch.testing.assert_close(model(ids), expected, atol=1e-5, rtol=3e-5)
    model.config._attn_implementation = "eager"
    model.config.output_attentions = True
    with pytest.raises(SpyreUnsupportedFeatureError, match="attention weights"):
        model(ids)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_with_fullgraph_blocks(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    original_compile: Callable[..., Any] = torch.compile

    def compile_eager(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
        return original_compile(fn, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", compile_eager)
    model = EmbeddingGemma2TextModel(_config()).to(dtype).eval()
    ids = torch.randint(3, 128, (2, 13))
    with torch.inference_mode():
        expected = model(ids).last_hidden_state
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, dtype)
        actual = model(ids).last_hidden_state
        cosine: torch.Tensor = F.cosine_similarity(
            actual.float(), expected.float(), dim=-1
        )
        assert cosine.min() > 0.99


@pytest.mark.parametrize("batch_size", [1, 2])
def test_gemma4_default_executor_matches_hf(
    monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(41)
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        global_head_dim=256,
        hidden_size_per_layer_input=64,
        vocab_size_per_layer_input=128,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=256,
    )
    model = Gemma4TextModel(cfg).eval()
    ids = torch.randint(3, 128, (batch_size, 9))
    mask = torch.ones_like(ids)
    if batch_size == 2:
        mask[1, 6:] = 0
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask).last_hidden_state
        setattr(model, "_spyre_swa_mode", None)
        hf_gemma4.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        actual: torch.Tensor = prefill_embed(
            hf_gemma4._run_backbone_forward, model, ids, mask
        )
        torch.testing.assert_close(
            actual[mask.bool()], expected[mask.bool()], atol=3e-6, rtol=3e-5
        )


@pytest.mark.parametrize("with_scale", [True, False])
def test_bf16_rmsnorm_matches_hf(
    monkeypatch: pytest.MonkeyPatch, with_scale: bool
) -> None:
    torch.manual_seed(37)
    norm = EmbeddingGemma2RMSNorm(128, with_scale=with_scale).to(torch.bfloat16)
    hidden = torch.randn(2, 7, 128, dtype=torch.bfloat16)
    with torch.inference_mode():
        if with_scale:
            norm.weight.copy_(torch.rand_like(norm.weight) + 0.5)
        expected: torch.Tensor = norm(hidden)
        torch.testing.assert_close(
            _gemma_commons.gemma4_rms_norm(
                hidden,
                norm.weight if with_scale else None,
                norm.variance_epsilon,
                weight_in_fp32=True,
            ),
            expected,
            atol=0,
            rtol=0,
        )
        monkeypatch.setattr(
            EmbeddingGemma2RMSNorm, "forward", hf_embeddinggemma2._norm_forward
        )
        torch.testing.assert_close(norm(hidden), expected, atol=0, rtol=0)


def test_gemma4_rmsnorm_preserves_bf16_rounding() -> None:
    hidden = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.bfloat16)
    weight = torch.tensor([0.75, 1.25, 0.875, 1.125], dtype=torch.bfloat16)
    # Captured from the existing cast-before-weight Gemma 4 helper. The third
    # value differs from FP32 weight multiplication (0.9609375).
    expected = torch.tensor(
        [[0.2734375, 0.9140625, 0.95703125, 1.640625]], dtype=torch.bfloat16
    )
    torch.testing.assert_close(
        _gemma_commons.gemma4_rms_norm(hidden, weight, 1e-6),
        expected,
        atol=0,
        rtol=0,
    )


def test_audio_matches_hf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(31)
    cfg = EmbeddingGemma2Config(
        text_config=_config().to_dict(),
        vision_config=None,
        audio_config={
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "output_proj_dims": 128,
            "subsampling_conv_channels": [32, 16],
            "attention_chunk_size": 4,
            "attention_context_left": 3,
        },
        image_token_id=129,
        audio_token_id=130,
        video_token_id=131,
    )
    model = EmbeddingGemma2Model(cfg).eval()
    features = torch.randn(1, 64, 32)
    features_mask = torch.ones(1, 64, dtype=torch.bool)
    with torch.inference_mode():
        audio = model.get_audio_features(features, features_mask, return_dict=True)
        num_tokens: int = int(audio.attention_mask.sum())
        ids = torch.tensor([[2] + [cfg.audio_token_id] * num_tokens + [1]])
        inputs: dict[str, torch.Tensor] = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "input_features": features,
            "input_features_mask": features_mask,
        }
        expected = model(**inputs)
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        actual = model(**inputs)
        torch.testing.assert_close(
            actual.last_hidden_state, expected.last_hidden_state, atol=3e-6, rtol=3e-5
        )
        torch.testing.assert_close(
            actual.audio_hidden_states, expected.audio_hidden_states
        )


@pytest.mark.slow
def test_checkpoint_multimodal_backend() -> None:
    # The CPU lane patches DEVICE before imports. Exercise the same public ST
    # inputs, score bounds and ranking checks used by the device suite.
    from tests.spyre.test_sentence_transformers_multimodal_spyre import (
        test_sentence_transformers_multimodal_backend as check_backend,
    )

    check_backend("google/embeddinggemma-2")


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_prepared_model_is_freed_by_refcount(
    monkeypatch: pytest.MonkeyPatch, multimodal: bool
) -> None:
    # The forwards bound by ``prepare_for_spyre`` and the vision tower's context
    # must not form reference cycles: a cycle keeps a model's device memory
    # until a cyclic ``gc.collect()``, so the next model load can run out.
    monkeypatch.setattr(torch, "compile", _eager_compile)
    torch.manual_seed(23)
    model: EmbeddingGemma2Model | EmbeddingGemma2TextModel
    if multimodal:
        model = EmbeddingGemma2Model(_multimodal_config()).eval()
        inputs = _image_inputs()
    else:
        model = EmbeddingGemma2TextModel(_config()).eval()
        inputs = {
            "input_ids": torch.tensor([[2, 5, 7, 1]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }
    with torch.inference_mode():
        hf_embeddinggemma2.prepare_for_spyre(model)
        set_rope_dtype(model, torch.float32)
        model(**inputs)
    owner = weakref.ref(model)

    gc.collect()
    gc.disable()
    try:
        del model
        assert (
            owner() is None
        ), "prepared EmbeddingGemma 2 model is kept alive by a cycle"
    finally:
        gc.enable()
