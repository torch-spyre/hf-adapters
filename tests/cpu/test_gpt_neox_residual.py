# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""GPT-NeoX must honor both residual architectures with partial RoPE."""

import pytest
import torch
from transformers import DynamicCache, GPTNeoXConfig, GPTNeoXForCausalLM

from hf_adapters import hf_common, hf_gpt_neox


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("head_dim", [32, 64, 96, 128])
@pytest.mark.parametrize("rotary_factor", [0.25, 1.0])
@torch.no_grad()
def test_residual_architecture_matches_hf_with_cache(
    monkeypatch: pytest.MonkeyPatch,
    parallel: bool,
    head_dim: int,
    rotary_factor: float,
) -> None:
    torch.manual_seed(17)

    def eager_compile(fn: object, **kwargs: object) -> object:
        return fn

    monkeypatch.setattr(torch, "compile", eager_compile)
    config = GPTNeoXConfig(
        vocab_size=129,
        hidden_size=4 * head_dim,
        intermediate_size=8 * head_dim,
        num_attention_heads=4,
        num_hidden_layers=2,
        max_position_embeddings=64,
        use_parallel_residual=parallel,
        partial_rotary_factor=rotary_factor,
    )
    model = GPTNeoXForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    next_ids = torch.tensor([[9], [10]])
    past = DynamicCache(config=config)
    reference_prefill = model(ids, past_key_values=past, use_cache=True).logits
    reference_decode = model(next_ids, past_key_values=past, use_cache=True).logits

    hf_gpt_neox.prepare_for_spyre(model)
    hf_common.set_rope_dtype(model, torch.float32)
    keys, values = hf_common.allocate_kv_caches(
        model, 2, 8, torch.float32, device="cpu"
    )
    prefill_mask = torch.zeros(2, 1, 4, 8)
    for index in range(4):
        prefill_mask[:, :, index, index + 1 :] = -torch.inf
    actual_prefill = hf_gpt_neox._run_forward(
        model,
        ids,
        torch.arange(4).unsqueeze(0).expand(2, -1),
        prefill_mask,
        keys,
        values,
        hf_common.make_cache_index(0, 4, "cpu"),
    )
    decode_mask = torch.zeros(2, 1, 1, 8)
    decode_mask[..., 5:] = -torch.inf
    actual_decode = hf_gpt_neox._run_forward(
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


@torch.no_grad()
def test_parallel_residual_preserves_hf_fp16_addition_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation exposes the rounding difference in regrouped residuals."""

    def eager_compile(fn: object, **kwargs: object) -> object:
        return fn

    monkeypatch.setattr(torch, "compile", eager_compile)
    config = GPTNeoXConfig(
        vocab_size=129,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_hidden_layers=1,
        max_position_embeddings=64,
        use_parallel_residual=True,
    )
    model = GPTNeoXForCausalLM(config).half().eval()
    layer = model.gpt_neox.layers[0]
    layer.input_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm = torch.nn.Identity()
    layer.attention.query_key_value.weight.zero_()
    layer.attention.query_key_value.bias.zero_()
    layer.attention.dense.weight.zero_()
    layer.attention.dense.bias.fill_(1.0)
    layer.mlp.dense_4h_to_h.weight.zero_()
    layer.mlp.dense_4h_to_h.bias.fill_(-2048.0)
    hidden = torch.full((1, 1, 128), 2048.0, dtype=torch.float16)
    positions = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.zeros(1, 1, 1, 1, dtype=torch.float16)
    reference = layer(
        hidden,
        attention_mask=mask,
        position_embeddings=model.gpt_neox.rotary_emb(hidden, positions),
    )
    assert torch.equal(reference, torch.ones_like(reference))

    hf_gpt_neox.prepare_for_spyre(model)
    hf_common.set_rope_dtype(model, torch.float16)
    keys, values = hf_common.allocate_kv_caches(
        model, 1, 1, torch.float16, device="cpu"
    )
    actual, _, _ = model._spyre_compiled_blocks[0](
        hidden,
        model._spyre_rope(hidden, positions),
        mask,
        keys[0],
        values[0],
        hf_common.make_cache_index(0, 1, "cpu"),
    )
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
