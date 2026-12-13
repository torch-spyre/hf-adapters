# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU rotary preparation must not copy buffers from an already placed model."""

import pytest
import torch
from transformers import GraniteConfig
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
