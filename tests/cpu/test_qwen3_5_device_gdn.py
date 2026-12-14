# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 causal adapters use the shared device DeltaNet without CPU recurrence."""

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import DynamicCache

from hf_adapters import _qwen_commons, hf_qwen3_5, hf_qwen3_5_moe
from tests._qwen3_5_helpers import qwen3_5_model, run_qwen3_5_chunks


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("key_heads", [1, 2])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_device_deltanet_chunks_match_native(
    monkeypatch: pytest.MonkeyPatch, moe: bool, key_heads: int, padded: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    reference: Any = qwen3_5_model(moe, key_heads=key_heads)
    adapted: Any = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    native_cache = DynamicCache(config=reference.config)
    expected: torch.Tensor = reference(
        ids,
        attention_mask=validity.long(),
        position_ids=positions,
        cache=native_cache,
        use_cache=True,
    ).logits
    adapter: Any = hf_qwen3_5_moe if moe else hf_qwen3_5
    original_qkv: Any = adapted.model.layers[0].linear_attn.in_proj_qkv
    original_z: Any = adapted.model.layers[0].linear_attn.in_proj_z
    monkeypatch.setattr(
        adapter,
        "_prepare_linear_attention_constants",
        hf_qwen3_5._prepare_spyre_linear_attention_constants,
    )
    adapter.prepare_for_spyre(adapted)
    assert adapted.model.layers[0].linear_attn.in_proj_qkv is original_qkv
    assert adapted.model.layers[0].linear_attn.in_proj_z is original_z

    def unexpected_cpu_recurrence(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Device DeltaNet must not enter the CPU convolution/recurrence")

    monkeypatch.setattr(hf_qwen3_5, "_delta_recurrence", unexpected_cpu_recurrence)
    monkeypatch.setattr(hf_qwen3_5, "_causal_conv_decode", unexpected_cpu_recurrence)
    actual, keys, values = run_qwen3_5_chunks(adapted, ids, validity, [64, 64, 1, 1, 1])
    torch.testing.assert_close(
        actual[validity], expected[validity], atol=3e-4, rtol=3e-4
    )
    for index in (0, 2):
        constants: _qwen_commons.GDNSpyreConstants = adapted.model.layers[
            index
        ].linear_attn._spyre_gdn
        native_conv: torch.Tensor | None = native_cache.get_conv_state(index)
        native_state: torch.Tensor | None = native_cache.get_recurrent_state(index)
        assert native_conv is not None and native_state is not None
        torch.testing.assert_close(
            keys[index],
            native_conv[..., -(constants.kernel_size - 1) :].transpose(1, 2),
            atol=3e-4,
            rtol=3e-4,
        )
        packed: torch.Tensor = values[index].reshape(
            2,
            ids.shape[0],
            constants.num_v_heads,
            constants.head_v_dim,
            constants.head_k_dim,
        )
        state: torch.Tensor = _qwen_commons.join_hilo(packed[0], packed[1])
        torch.testing.assert_close(
            state, native_state.transpose(-1, -2), atol=3e-4, rtol=3e-4
        )
        assert keys[index].count_nonzero() > 0
        assert values[index].count_nonzero() > 0
    repeated, _, _ = run_qwen3_5_chunks(adapted, ids, validity, [64, 64, 1, 1, 1])
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)
