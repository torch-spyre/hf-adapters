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

"""CPU accuracy test for Transformers decision models (``AutoModelForDecision``).

Scores one request with stock ``model.decide`` as the reference, then loads the
model with ``AutoSpyreModelForDecision`` and scores it through the same
``decide``. The ``force_eager`` fixture bypasses compilation. Both paths run in
fp32, so the comparison checks the Spyre-form DeltaNet core rather than bf16
rounding order.
The prompts are longer than one stick, so the readout steps through several
DeltaNet chunks.
"""

import gc
import sys

import pytest
import torch
import torch.nn.functional as F
from _decision_helpers import decide_request
from transformers import AutoModelForDecision, AutoTokenizer

from hf_adapters.hf_common import BLOCK_SIZE
from tests.model_registry import DECISION_PATHS, REMOTE_CODE_PATHS

pytestmark = [
    pytest.mark.model_harness("decision"),
    pytest.mark.usefixtures("force_eager"),
]

COS_THRESHOLD: float = 0.999
PROB_ATOL: float = 0.01


@pytest.mark.parametrize("model_path", DECISION_PATHS, ids=DECISION_PATHS)
def test_decision_cpu_accuracy(model_path: str, trust_remote_code: bool | None) -> None:
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    ref_model = AutoModelForDecision.from_pretrained(
        model_path, dtype=torch.float32, trust_remote_code=trust_remote_code
    )
    ref_scores, ref_answers, prompt_lengths = decide_request(ref_model, tokenizer)
    del ref_model
    gc.collect()
    assert max(prompt_lengths) > BLOCK_SIZE

    model = auto_spyre_model.AutoSpyreModelForDecision.from_pretrained(
        model_path, dtype=torch.float32, trust_remote_code=trust_remote_code
    )
    scores, answers, _ = decide_request(model, tokenizer)
    repeat_scores, _, _ = decide_request(model, tokenizer)

    assert len(scores) == len(ref_scores)
    for score, ref_score, repeat_score in zip(scores, ref_scores, repeat_scores):
        assert score.shape == ref_score.shape
        assert torch.isfinite(score).all()
        assert torch.equal(repeat_score, score)
        assert score.argmax() == ref_score.argmax()
        assert F.cosine_similarity(score, ref_score, dim=0) >= COS_THRESHOLD
        torch.testing.assert_close(
            score.softmax(-1), ref_score.softmax(-1), atol=PROB_ATOL, rtol=0
        )
    assert answers.keys() == ref_answers.keys()
    for name, ref_answer in ref_answers.items():
        assert answers[name]["type"] == ref_answer["type"]
