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

"""CPU accuracy of the RNN-T / TDT path (Spyre encoder graphs run eagerly on CPU).

The encoder is the same adapter as CTC; these tests check what is new for
transducers: ``get_audio_features`` returns stock-shaped encoder features and
mask, the stock decoding loop then produces the stock token sequence, padding is
masked, unsupported options fail clearly, and the CPU-side decoder parts keep
stock's dtypes and weights.
"""

import sys

import pytest
import torch
from transformers import AutoProcessor

from tests._ctc_helpers import (
    SAMPLE_RATE,
    STOCK_TRANSDUCER,
    check_cpu_parts_exact,
    check_short_clip,
    compare_transducer,
    spyre_layer_dtype,
    synthetic_audio,
)
from tests.cpu.conftest import _unwrap_compiled_blocks
from tests.model_registry import TRANSDUCER_MODELS, TRANSDUCER_PATHS

pytestmark = pytest.mark.model_harness("transducer")

HEADS = {info["path"]: info["head"] for info in TRANSDUCER_MODELS.values()}


def _spyre_cls(head: str):
    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    return {
        "rnnt": auto_spyre_model.AutoSpyreModelForRNNT,
        "tdt": auto_spyre_model.AutoSpyreModelForTDT,
    }[head]


# Accuracy is measured with ``dtype=torch.float32`` (CPU parts fp32, Spyre layers in
# SPYRE_DTYPE) against stock fp32, so it measures the Spyre path rather than the
# config's default dtype (the parakeet-ctc configs default to bf16, as stock HF loads
# them; default-dtype parity with stock is test_load_dtypes_match_stock).
def _load(model_path: str):
    model = _spyre_cls(HEADS[model_path]).from_pretrained(
        model_path, dtype=torch.float32
    )
    _unwrap_compiled_blocks(model)
    return model


@pytest.mark.parametrize("model_path", TRANSDUCER_PATHS, ids=TRANSDUCER_PATHS)
def test_transducer_matches_stock(model_path: str) -> None:
    compare_transducer(
        model_path,
        HEADS[model_path],
        _load,
        mean_cosine=0.999,
        min_cosine=0.99,
        max_token_edit_ratio=0.0,
        speech_min_cosine=0.9,
        max_speech_wer=0.0,
    )


@pytest.mark.parametrize("model_path", TRANSDUCER_PATHS, ids=TRANSDUCER_PATHS)
def test_transducer_short_clip_padding_is_masked(model_path: str) -> None:
    processor = AutoProcessor.from_pretrained(model_path)
    ref = (
        STOCK_TRANSDUCER[HEADS[model_path]]
        .from_pretrained(model_path, dtype=torch.float32)
        .eval()
    )
    check_short_clip(
        _load(model_path), ref, processor, mean_cosine=0.999, min_cosine=0.99
    )


@pytest.mark.parametrize("model_path", TRANSDUCER_PATHS, ids=TRANSDUCER_PATHS)
def test_transducer_api_and_precision(model_path: str) -> None:
    """Stock methods run over the Spyre encoder; unsupported options fail clearly;
    the CPU parts (front end, depthwise convs, projector, decoder, joint) equal
    stock fp32 in dtype and value."""
    path = model_path
    hf_common = sys.modules["hf_adapters.hf_common"]
    cls = _spyre_cls(HEADS[path])
    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="Tensor"):
        cls.from_pretrained(path, tp_plan="auto")

    model = _load(path)
    assert "get_audio_features" not in vars(model) and "generate" not in vars(model)
    assert "forward" in vars(model.encoder)
    processor = AutoProcessor.from_pretrained(path)
    inputs = processor(
        synthetic_audio(3.0), sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )
    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="output_hidden"):
        model.get_audio_features(**inputs, output_hidden_states=True)
    assert (
        model.get_audio_features(**inputs, output_attention_mask=False).attention_mask
        is None
    )

    assert spyre_layer_dtype(model) == torch.bfloat16
    for name in ("encoder_projector", "decoder", "joint", "encoder.subsampling"):
        assert name in model._spyre_cpu_submodules
    ref = STOCK_TRANSDUCER[HEADS[path]].from_pretrained(path, dtype=torch.float32)
    assert next(model.joint.parameters()).dtype == ref.dtype == torch.float32
    check_cpu_parts_exact(model, ref)


def test_transducer_class_rejects_other_heads() -> None:
    """Each task class only accepts its own config type."""
    hf_common = sys.modules["hf_adapters.hf_common"]
    by_head = {head: path for path, head in HEADS.items()}
    with pytest.raises(hf_common.SpyreNoAdapterError):
        _spyre_cls("rnnt").from_pretrained(by_head["tdt"])
