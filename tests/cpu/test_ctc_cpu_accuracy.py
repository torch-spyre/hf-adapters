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
contract (stock ``forward``/``generate``, only the encoder replaced), and that the
CPU parts keep stock's dtypes and weights. Every test runs per ``model_path``, so
``--model-path`` selects the checkpoint.
"""

import sys

import pytest
import torch
from transformers import AutoModelForCTC, AutoProcessor, ParakeetForCTC

from tests._ctc_helpers import (
    SAMPLE_RATE,
    LastModelCache,
    check_cpu_parts_exact,
    check_exact_window,
    check_long_audio,
    check_short_clip,
    compare_ctc,
    id_agreement_floor,
    long_audio_id_agreement_floor,
    spyre_layer_dtype,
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


MODEL_PATHS = pytest.mark.parametrize("model_path", CTC_PATHS, ids=CTC_PATHS)


@MODEL_PATHS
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


def _load_pair(path: str):
    processor = AutoProcessor.from_pretrained(path)
    ref = AutoModelForCTC.from_pretrained(path, dtype=torch.float32).eval()
    return processor, _load(path), ref


_PAIRS = LastModelCache(_load_pair)


@pytest.fixture(scope="module", autouse=True)
def _release_pairs():
    yield
    _PAIRS.clear()


@pytest.fixture
def ctc_pair(model_path: str):
    """(processor, adapter model, stock fp32 model) for ``model_path``."""
    return _PAIRS.get(model_path)


@MODEL_PATHS
def test_ctc_long_audio_runs_two_windows(ctc_pair, model_path: str) -> None:
    processor, model, ref = ctc_pair
    check_long_audio(
        model,
        ref,
        processor,
        first_window_mean_cosine=0.995,
        first_window_min_cosine=0.98,
        min_id_agreement=long_audio_id_agreement_floor(CTC_MODELS, model_path),
    )


@MODEL_PATHS
def test_ctc_short_clip_padding_is_masked(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_short_clip(model, ref, processor, mean_cosine=0.999, min_cosine=0.99)


@MODEL_PATHS
def test_ctc_exact_window_fills_extra_frame(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_exact_window(model, ref, processor, min_cosine=0.98)


@MODEL_PATHS
def test_ctc_api_contract(ctc_pair) -> None:
    """Stock ``forward``/``generate`` run over the Spyre encoder; only
    ``encoder.forward`` is replaced, and it rejects what it cannot serve."""
    processor, model, _ = ctc_pair
    hf_common = sys.modules["hf_adapters.hf_common"]
    inputs = processor(
        synthetic_audio(3.0), sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )

    assert "forward" not in vars(model) and "generate" not in vars(model)
    assert type(model).forward is ParakeetForCTC.forward
    assert "forward" in vars(model.encoder)

    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="output_att"):
        model(**inputs, output_attentions=True)
    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="output_hid"):
        model(**inputs, output_hidden_states=True)

    # Stock CTC loss (evaluation only: no backward through the Spyre encoder).
    loss = model(**inputs, labels=torch.ones(1, 4, dtype=torch.long)).loss
    assert loss is not None and torch.isfinite(loss)

    out = model.generate(**inputs, return_dict_in_generate=True)
    torch.testing.assert_close(out.sequences, model.generate(**inputs))
    torch.testing.assert_close(out.logits, model(**inputs).logits)


@MODEL_PATHS
def test_ctc_rejects_tensor_parallel(model_path: str) -> None:
    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    hf_common = sys.modules["hf_adapters.hf_common"]
    with pytest.raises(hf_common.SpyreUnsupportedFeatureError, match="Tensor"):
        auto_spyre_model.AutoSpyreModelForCTC.from_pretrained(
            model_path, tp_plan="auto"
        )


@MODEL_PATHS
def test_ctc_precision_split(ctc_pair) -> None:
    """With ``dtype=torch.float32`` the CPU parts (subsampling, positions, depthwise
    convs, CTC head) equal stock fp32; the encoder layers on Spyre are bf16."""
    _, model, ref = ctc_pair
    assert spyre_layer_dtype(model) == torch.bfloat16
    assert model.ctc_head.weight.dtype == ref.dtype == torch.float32
    check_cpu_parts_exact(model, ref)
