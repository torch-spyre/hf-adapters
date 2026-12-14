# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU rotary preparation must not copy buffers from an already placed model."""

import pytest
import torch
from transformers import GptOssConfig, GraniteConfig
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssRotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.models.granite.modeling_granite import GraniteRotaryEmbedding

from hf_adapters.hf_common import make_cpu_rotary_embedding


@pytest.mark.parametrize("source_device", ["cpu", "meta"])
@pytest.mark.parametrize("rope_type", ["default", "linear", "dynamic", "yarn"])
def test_cpu_rope_rebuilds_frequencies_after_model_placement(source_device, rope_type):
    parameters = {"rope_type": rope_type, "rope_theta": 10000.0}
    if rope_type != "default":
        parameters["factor"] = 2.0
    config = GraniteConfig(
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        rope_parameters=parameters,
    )
    reference = GraniteRotaryEmbedding(config)
    parent = torch.nn.Module()
    parent.rotary_emb = GraniteRotaryEmbedding(config).to(
        device=source_device, dtype=torch.bfloat16
    )
    buffers = dict(parent.rotary_emb.named_buffers())

    # TP preparation can run after placement, and under a non-CPU default
    # device. Meta ensures the wrapper cannot recover values by reading or
    # copying the original buffers; it must let HF regenerate them on CPU.
    with torch.device("meta"):
        parent.rope = make_cpu_rotary_embedding(parent.rotary_emb, padded_head_dim=128)
    assert all(
        getattr(parent.rotary_emb, name) is value for name, value in buffers.items()
    )
    parent.to(dtype=torch.float16)
    hidden = torch.empty(2, 3, 128, dtype=torch.bfloat16)

    # Dynamic RoPE must extend and reset its private CPU state correctly.
    for positions in (
        [[0, 8192, 32767], [1, 16384, 32766]],
        [[0, 1, 2], [3, 4, 5]],
    ):
        ids = torch.tensor(positions)
        expected = reference(hidden, ids)
        actual = parent.rope(hidden, ids)
        for got, want, identity in zip(actual, expected, (1.0, 0.0), strict=True):
            assert got.device.type == "cpu"
            assert got.dtype == hidden.dtype
            torch.testing.assert_close(got[..., :32], want[..., :32], rtol=0, atol=0)
            torch.testing.assert_close(got[..., 64:96], want[..., 32:], rtol=0, atol=0)
            assert torch.all(got[..., 32:64] == identity)
            assert torch.all(got[..., 96:] == identity)


@pytest.mark.parametrize("source_device", ["cpu", "meta"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("rope_type", ["default", "yarn"])
def test_gpt_oss_half_width_rope_matches_hf(source_device, dtype, head_dim, rope_type):
    torch.manual_seed(837)
    parameters = {"rope_type": rope_type, "rope_theta": 150000.0}
    if rope_type == "yarn":
        parameters.update(factor=32.0, original_max_position_embeddings=4096)
    config = GptOssConfig(head_dim=head_dim, rope_parameters=parameters)
    reference = GptOssRotaryEmbedding(config)
    source = GptOssRotaryEmbedding(config).to(device=source_device, dtype=dtype)
    with torch.device("meta"):
        rope = make_cpu_rotary_embedding(source, padded_head_dim=128, half_width=True)
    hidden = torch.empty(2, 3, 128, dtype=dtype)
    ids = torch.tensor([[0, 8192, 32767], [1, 16384, 32766]])
    expected_cos, expected_sin = reference(hidden, ids)
    cos, sin = rope(hidden, ids)
    assert cos.shape == sin.shape == (2, 3, 64)
    assert cos.dtype == sin.dtype == dtype
    for got, want, identity in zip(
        (cos, sin), (expected_cos, expected_sin), (1.0, 0.0), strict=True
    ):
        torch.testing.assert_close(got[..., : head_dim // 2], want, rtol=0, atol=0)
        assert torch.all(got[..., head_dim // 2 :] == identity)

    # Use HF's actual half-width application on padded Q/K and verify that
    # identity padding preserves every original rotary lane exactly.
    query = torch.randn(2, 2, 3, head_dim, dtype=dtype)
    key = torch.randn(2, 1, 3, head_dim, dtype=dtype)
    expected = apply_rotary_pos_emb(query, key, expected_cos, expected_sin)
    padded = [
        torch.nn.functional.pad(
            x.unflatten(-1, (2, -1)), (0, (128 - head_dim) // 2)
        ).flatten(-2)
        for x in (query, key)
    ]
    actual = apply_rotary_pos_emb(*padded, cos, sin)
    for got, want in zip(actual, expected, strict=True):
        halves = got.unflatten(-1, (2, -1))
        torch.testing.assert_close(
            halves[..., : head_dim // 2].flatten(-2), want, rtol=0, atol=0
        )
        assert torch.count_nonzero(halves[..., head_dim // 2 :]) == 0
