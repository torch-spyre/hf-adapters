# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise sliding-mask eviction and YaRN on device without a long 7B prompt."""

from typing import Any

import torch
import torch.nn.functional as F

from hf_adapters import hf_olmo3
from hf_adapters.hf_common import move_model_to_spyre
from tests._olmo3_helpers import make_tiny_olmo3
from tests.spyre.test_e2e_token_compare_spyre import (
    adapter_greedy_steps,
    hf_greedy_steps,
)


def test_long_prompt_prefill_and_decode_spyre() -> None:
    model = make_tiny_olmo3()
    ids = torch.randint(1, model.config.vocab_size, (1, 139))
    reference: list[dict[str, Any]] = hf_greedy_steps(model, ids, num_decode=4)
    move_model_to_spyre(model, hf_olmo3, torch.bfloat16)
    actual: list[dict[str, Any]] = adapter_greedy_steps(
        hf_olmo3._run_forward, model, ids, num_decode=4
    )
    for expected, observed in zip(reference, actual, strict=True):
        assert torch.isfinite(observed["logits"]).all()
        assert observed["token"] == expected["token"]
        cosine: float = F.cosine_similarity(
            observed["logits"].float(), expected["logits"].float(), dim=0
        ).item()
        assert cosine >= 0.99, cosine
