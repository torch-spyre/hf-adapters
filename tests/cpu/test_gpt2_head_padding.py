# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""GPT-2 head alignment must preserve stock attention and cached decode."""

import pytest
import torch
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel

from hf_adapters import hf_common, hf_gpt2


@pytest.mark.parametrize("head_dim", [32, 48, 64, 80])
@pytest.mark.parametrize("scale_attn_weights", [True, False])
@pytest.mark.parametrize("inverse_layer_scale", [True, False])
@torch.no_grad()
def test_padded_heads_match_hf_prefill_and_decode(
    monkeypatch: pytest.MonkeyPatch,
    head_dim: int,
    scale_attn_weights: bool,
    inverse_layer_scale: bool,
) -> None:
    torch.manual_seed(17)

    def eager_compile(fn: object, **kwargs: object) -> object:
        return fn

    monkeypatch.setattr(torch, "compile", eager_compile)
    config = GPT2Config(
        vocab_size=129,
        n_embd=4 * head_dim,
        n_head=4,
        n_layer=2,
        n_positions=64,
        scale_attn_weights=scale_attn_weights,
        scale_attn_by_inverse_layer_idx=inverse_layer_scale,
    )
    config._attn_implementation = "eager"
    model = GPT2LMHeadModel(config).eval()
    # Nonzero QKV and output biases exercise per-head bias padding too.
    for layer in model.transformer.h:
        layer.attn.c_attn.bias.normal_(mean=0.0, std=0.02)
        layer.attn.c_proj.bias.normal_(mean=0.0, std=0.02)

    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    next_ids = torch.tensor([[9], [10]])
    past = DynamicCache(config=config)
    reference_prefill = model(ids, past_key_values=past, use_cache=True).logits
    reference_decode = model(next_ids, past_key_values=past, use_cache=True).logits

    # Reference must run before prepare_for_spyre changes the model in-place.
    hf_gpt2.prepare_for_spyre(model)
    padded_dim = ((head_dim + 63) // 64) * 64
    assert model._spyre_kv_shapes == [(4, padded_dim, padded_dim)] * 2
    for layer in model.transformer.h:
        assert layer.attn.head_dim == padded_dim
        assert layer.attn.q_proj.out_features == 4 * padded_dim
        assert layer.attn.c_proj.in_features == 4 * padded_dim

    keys, values = hf_common.allocate_kv_caches(
        model, 2, 8, torch.float32, device="cpu"
    )
    positions = torch.arange(4).unsqueeze(0).expand(2, -1)
    prefill_mask = torch.zeros(2, 1, 4, 8)
    for index in range(4):
        prefill_mask[:, :, index, index + 1 :] = -torch.inf
    actual_prefill = hf_gpt2._run_forward(
        model,
        ids,
        positions,
        prefill_mask,
        keys,
        values,
        hf_common.make_cache_index(0, 4, "cpu"),
    )
    decode_mask = torch.zeros(2, 1, 1, 8)
    decode_mask[..., 5:] = -torch.inf
    actual_decode = hf_gpt2._run_forward(
        model,
        next_ids,
        torch.full((2, 1), 4),
        decode_mask,
        keys,
        values,
        hf_common.make_cache_index(4, 1, "cpu"),
    )
    torch.testing.assert_close(actual_prefill, reference_prefill, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_decode, reference_decode, rtol=1e-5, atol=1e-6)
