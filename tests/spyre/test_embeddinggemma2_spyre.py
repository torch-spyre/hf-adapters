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

"""Compile EG2's heterogeneous encoder blocks and verify local-window edges."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
    EmbeddingGemma2RMSNorm,
    EmbeddingGemma2TextModel,
)

from hf_adapters import hf_embeddinggemma2
from hf_adapters.hf_common import move_model_to_spyre
from tests.cpu.test_embeddinggemma2 import _config


def test_tiny_embeddinggemma2_spyre(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        EmbeddingGemma2RMSNorm, "forward", EmbeddingGemma2RMSNorm.forward
    )
    torch.manual_seed(17)
    model = EmbeddingGemma2TextModel(_config()).to(torch.bfloat16).eval()
    model.requires_grad_(False)
    ids = torch.randint(3, 128, (2, 13))
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask).last_hidden_state
        move_model_to_spyre(model, hf_embeddinggemma2, torch.bfloat16)
        actual = model(ids, attention_mask=mask).last_hidden_state
        cosine = F.cosine_similarity(actual.float(), expected.float(), dim=-1)
        print(f"Minimum token cosine: {cosine[mask.bool()].min().item():.6f}")
        # Match the multimodal suite's bound: bf16 device softmax/reductions
        # can differ from CPU, especially for random untrained attention.
        assert cosine[mask.bool()].min() > 0.99
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            model(ids, attention_mask=mask).last_hidden_state, actual
        )
