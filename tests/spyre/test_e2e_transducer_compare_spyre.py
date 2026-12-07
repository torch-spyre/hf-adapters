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
E2E RNN-T / TDT speech-recognition accuracy: stock fp32 CPU vs the Spyre encoder.

Loads each stock transducer on CPU for a reference, then loads via
``AutoSpyreModelForRNNT`` / ``AutoSpyreModelForTDT`` (conformer layers on Spyre,
the stock decoding loop on CPU) and asserts encoder-feature cosine, greedy
token sequences within a per-model token-edit ceiling of stock (default 5%;
16-bit noise can flip a near tie), padded-batch behaviour and masked padding on
a short clip.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_e2e_transducer_compare_spyre.py
    pytest -s -vvv tests/spyre/test_e2e_transducer_compare_spyre.py --model-path nvidia/parakeet-tdt-0.6b-v3
"""

from functools import partial

import pytest
import torch
from model_registry import TRANSDUCER_MODELS, TRANSDUCER_PATHS
from transformers import AutoProcessor

from hf_adapters import AutoSpyreModelForRNNT, AutoSpyreModelForTDT
from tests._ctc_helpers import (
    STOCK_TRANSDUCER,
    check_short_clip,
    compare_transducer,
    spyre_token_edit_ceiling,
)

pytestmark = pytest.mark.model_harness("transducer")

HEADS = {info["path"]: info["head"] for info in TRANSDUCER_MODELS.values()}
SPYRE = {"rnnt": AutoSpyreModelForRNNT, "tdt": AutoSpyreModelForTDT}


@pytest.mark.parametrize("model_path", TRANSDUCER_PATHS, ids=TRANSDUCER_PATHS)
def test_e2e_transducer_compare_spyre(model_path: str) -> None:
    head = HEADS[model_path]
    compare_transducer(
        model_path,
        head,
        partial(SPYRE[head].from_pretrained, dtype=torch.float32),
        mean_cosine=0.99,
        min_cosine=0.98,
        max_token_edit_ratio=spyre_token_edit_ceiling(TRANSDUCER_MODELS, model_path),
        speech_min_cosine=0.8,
        max_speech_wer=0.05,
    )


@pytest.mark.parametrize("model_path", TRANSDUCER_PATHS, ids=TRANSDUCER_PATHS)
def test_e2e_transducer_short_clip_spyre(model_path: str) -> None:
    head = HEADS[model_path]
    processor = AutoProcessor.from_pretrained(model_path)
    ref = STOCK_TRANSDUCER[head].from_pretrained(model_path, dtype=torch.float32).eval()
    model = SPYRE[head].from_pretrained(model_path, dtype=torch.float32)
    check_short_clip(model, ref, processor, mean_cosine=0.99, min_cosine=0.98)
