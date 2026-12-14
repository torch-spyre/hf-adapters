# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dense/MoE causal generation with convolution and DeltaNet state on Spyre."""

import copy
import tempfile
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch_spyre  # noqa: F401

from hf_adapters import hf_common, hf_qwen3_5, hf_qwen3_5_moe
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from tests._qwen3_5_helpers import qwen3_5_model, run_qwen3_5_chunks


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_device_deltanet_chunks_spyre(
    monkeypatch: pytest.MonkeyPatch, moe: bool, padded: bool
) -> None:
    reference: Any = qwen3_5_model(moe, torch.float16)
    adapted: Any = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        ids, attention_mask=validity.long(), position_ids=positions, use_cache=False
    ).logits
    adapter: Any = hf_qwen3_5_moe if moe else hf_qwen3_5
    hf_common.move_model_to_spyre(adapted, adapter, torch.float16)

    def unexpected_cpu_recurrence(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Spyre DeltaNet must not call CPU convolution/recurrence")

    monkeypatch.setattr(hf_qwen3_5, "_delta_recurrence", unexpected_cpu_recurrence)
    monkeypatch.setattr(hf_qwen3_5, "_causal_conv_decode", unexpected_cpu_recurrence)
    actual, keys, values = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} minimum cosine={cosine[validity].min().item()}",
        flush=True,
    )
    assert cosine[validity].min().item() > 0.999
    for index in (0, 2):
        assert keys[index].device.type == "spyre"
        assert values[index].device.type == "spyre"
        assert values[index].dtype == torch.float16
        assert keys[index].cpu().count_nonzero() > 0
        assert values[index].cpu().count_nonzero() > 0
    repeated, _, _ = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.no_grad()
def test_tp_device_deltanet_generation_spyre(moe: bool) -> None:
    if not dist.is_initialized() or dist.get_world_size() != 2:
        pytest.skip("Requires two Spyre ranks")
    reference: Any = qwen3_5_model(moe, torch.float16)
    ids: torch.Tensor = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected: Any = reference.generate(input_ids=ids, **kwargs)
    with tempfile.TemporaryDirectory(prefix="qwen35-device-tp-") as checkpoint:
        paths: list[str] = [checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        model: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()
    actual: Any = model.generate(input_ids=ids, **kwargs)
    torch.testing.assert_close(
        actual.sequences.cpu(), expected.sequences, atol=0, rtol=0
    )
    for got, wanted in zip(actual.logits, expected.logits, strict=True):
        cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.999
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} rank {dist.get_rank()}: generation passed",
        flush=True,
    )
