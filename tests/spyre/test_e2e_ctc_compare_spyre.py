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
E2E CTC speech-recognition accuracy: stock fp32 CPU logits vs the Spyre encoder.

Loads the stock model on CPU for a reference forward, then loads via
``AutoSpyreModelForCTC`` (conformer layers on Spyre) and asserts per-frame logit
cosine, greedy-id agreement, tuple/dict output parity and padded-batch behaviour.
For the smallest checkpoint it also checks audio longer than one encoder window
(two windows), a short clip that is mostly padding, and a clip of exactly one
window, on the device.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_e2e_ctc_compare_spyre.py
    pytest -s -vvv tests/spyre/test_e2e_ctc_compare_spyre.py --model-path nvidia/parakeet-ctc-0.6b
"""

from functools import partial

import pytest
import torch
from model_registry import CTC_MODELS, CTC_PATHS
from transformers import AutoModelForCTC, AutoProcessor

from hf_adapters import AutoSpyreModelForCTC
from tests._ctc_helpers import (
    LastModelCache,
    check_exact_window,
    check_long_audio,
    check_short_clip,
    compare_ctc,
    id_agreement_floor,
    long_audio_id_agreement_floor,
)

pytestmark = pytest.mark.model_harness("ctc")


MODEL_PATHS = pytest.mark.parametrize("model_path", CTC_PATHS, ids=CTC_PATHS)


@MODEL_PATHS
def test_e2e_ctc_compare_spyre(model_path: str) -> None:
    compare_ctc(
        model_path,
        partial(AutoSpyreModelForCTC.from_pretrained, dtype=torch.float32),
        mean_cosine=0.99,
        min_cosine=0.98,
        min_id_agreement=id_agreement_floor(CTC_MODELS, model_path),
        speech_min_cosine=0.8,
        max_speech_wer=0.05,
    )


def _load_pair(path: str):
    processor = AutoProcessor.from_pretrained(path)
    ref = AutoModelForCTC.from_pretrained(path, dtype=torch.float32).eval()
    return (
        processor,
        AutoSpyreModelForCTC.from_pretrained(path, dtype=torch.float32),
        ref,
    )


_PAIRS = LastModelCache(_load_pair)


@pytest.fixture(scope="module", autouse=True)
def _release_pairs():
    yield
    _PAIRS.clear()


@pytest.fixture
def ctc_pair(model_path: str):
    """(processor, Spyre model, stock fp32 CPU model) for ``model_path``."""
    return _PAIRS.get(model_path)


@MODEL_PATHS
def test_e2e_ctc_long_audio_spyre(ctc_pair, model_path: str) -> None:
    processor, model, ref = ctc_pair
    check_long_audio(
        model,
        ref,
        processor,
        first_window_mean_cosine=0.99,
        first_window_min_cosine=0.98,
        min_id_agreement=long_audio_id_agreement_floor(CTC_MODELS, model_path),
    )


@MODEL_PATHS
def test_e2e_ctc_short_clip_spyre(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_short_clip(model, ref, processor, mean_cosine=0.99, min_cosine=0.98)


@MODEL_PATHS
def test_e2e_ctc_exact_window_spyre(ctc_pair) -> None:
    processor, model, ref = ctc_pair
    check_exact_window(model, ref, processor, min_cosine=0.98)
