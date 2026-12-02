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

"""CPU accuracy of the CTC adapter path (Spyre graphs run eagerly on CPU).

Checks the Spyre rewrites in ``hf_parakeet`` (LayerNorm pre-scale, GLU, one-hot
rel_shift, padded positions, two-stage layer split, windowing, padded batches)
against the stock fp32 model, without Spyre hardware. Also covers audio longer
than one encoder window, a clip of exactly one window, the task class's API
contract, and that the CPU parts keep stock's dtypes and weights.
"""

import sys

import pytest
import torch
from transformers import AutoModelForCTC, AutoProcessor

from tests._ctc_helpers import (
    DEFAULT_MIN_ID_AGREEMENT,
    SAMPLE_RATE,
    check_cpu_parts_exact,
    check_exact_window,
    check_long_audio,
    check_short_clip,
    compare_ctc,
    id_agreement_floor,
    synthetic_audio,
)
from tests.cpu.conftest import _unwrap_compiled_blocks
from tests.model_registry import CTC_MODELS, CTC_PATHS

pytestmark = pytest.mark.model_harness("ctc")


# Accuracy is measured with ``dtype=torch.float32`` (CPU parts fp32, Spyre layers in
# SPYRE_DTYPE) against stock fp32, so it measures the Spyre path rather than the
# config's default dtype (the parakeet-ctc configs default to bf16, as stock HF loads
# them; default-dtype parity with stock is test_load_dtypes_match_stock).
def _load(model_path: str):
    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    model = auto_spyre_model.AutoSpyreModelForCTC.from_pretrained(
        model_path, dtype=torch.float32
    )
    _unwrap_compiled_blocks(model)
    return model


@pytest.mark.parametrize("model_path", CTC_PATHS, ids=CTC_PATHS)
def test_ctc_native_forward(model_path: str) -> None:
    compare_ctc(
        model_path,
        _load,
        mean_cosine=0.995,
        min_cosine=0.98,
        min_id_agreement=id_agreement_floor(CTC_MODELS, model_path),
        speech_min_cosine=0.9,
        max_speech_wer=0.0,
    )


# --- window, API and precision checks: model-independent, so the smallest checkpoint


@pytest.fixture(scope="module")
def ctc_pair():
    """(processor, adapter model, stock fp32 model) for the smallest CTC checkpoint."""
    path = CTC_PATHS[0]
    processor = AutoProcessor.from_pretrained(path)
    ref = AutoModelForCTC.from_pretrained(path, dtype=torch.float32).eval()
    yield processor, _load(path), ref


def test_ctc_long_audio_runs_two_windows(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_long_audio(
        model,
        ref,
        processor,
        first_window_mean_cosine=0.995,
        first_window_min_cosine=0.98,
        min_id_agreement=DEFAULT_MIN_ID_AGREEMENT,
    )


def test_ctc_short_clip_padding_is_masked(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_short_clip(model, ref, processor, mean_cosine=0.999, min_cosine=0.99)


def test_ctc_exact_window_fills_extra_frame(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_exact_window(model, ref, processor, min_cosine=0.98)


def test_ctc_api_contract(ctc_pair) -> None:
    processor, model, _ = ctc_pair
    hf_common = sys.modules["hf_adapters.hf_common"]
    inputs = processor(
        synthetic_audio(3.0), sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )

    with pytest.raises(hf_common.SpyreUnsupportedFeatureError):
        model(**inputs, labels=torch.zeros(1, 4, dtype=torch.long))
    with pytest.raises(TypeError, match="Unsupported forward arguments"):
        model(**inputs, output_attentions=True)
    with pytest.raises(TypeError, match="Unsupported generate arguments"):
        model.generate(**inputs, num_beams=4)

    out = model.generate(**inputs, return_dict_in_generate=True)
    torch.testing.assert_close(out.sequences, model.generate(**inputs))
    torch.testing.assert_close(out.logits, model(**inputs).logits)


def test_ctc_rejects_tensor_parallel() -> None:
    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    hf_common = sys.modules["hf_adapters.hf_common"]
    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="Tensor"):
        auto_spyre_model.AutoSpyreModelForCTC.from_pretrained(
            CTC_PATHS[0], tp_plan="auto"
        )


def test_ctc_precision_split(ctc_pair) -> None:
    """With ``dtype=torch.float32`` the CPU parts (subsampling, positions, depthwise
    convs, CTC head) equal stock fp32; the encoder layers on Spyre are bf16."""
    _, model, ref = ctc_pair
    assert model._spyre_dtype == torch.bfloat16
    assert model._spyre_cpu_dtype == ref.dtype == torch.float32
    check_cpu_parts_exact(model, ref)
