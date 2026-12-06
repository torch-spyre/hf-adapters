# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compile Qwen4 hybrid text generation on real Spyre with small stock weights."""

import copy
import tempfile
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch_spyre  # noqa: F401

from hf_adapters import hf_common, hf_qwen4_moe
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from tests._qwen4_helpers import qwen4_model, run_qwen4_chunks


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_hybrid_chunks_and_decode_spyre(padded: bool) -> None:
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    # The native reference must run before preparation changes model modules.
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    assert cosine[validity].min().item() > 0.99
    torch.testing.assert_close(
        actual.argmax(-1)[validity], expected.argmax(-1)[validity]
    )
    repeated, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("spyre_tp_group")
@torch.no_grad()
def test_tp_generation_spyre() -> None:
    reference = qwen4_model(torch.float16)
    ids = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected = reference.generate(input_ids=ids, **kwargs)
    with tempfile.TemporaryDirectory(prefix="qwen4-tp-") as local_checkpoint:
        paths = [local_checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()
    actual = loaded.generate(input_ids=ids, **kwargs)
    torch.testing.assert_close(actual.sequences.cpu(), expected.sequences)
    for got, wanted in zip(actual.logits, expected.logits):
        assert torch.isfinite(got.cpu()).all()
        cosine = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.99
