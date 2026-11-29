# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Small OLMo 3 checkpoint exercising mixed attention and distinct RoPE types."""

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM


def make_tiny_olmo3() -> Olmo3ForCausalLM:
    torch.manual_seed(789)
    config = Olmo3Config(
        vocab_size=129,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        sliding_window=32,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 64,
            },
        },
        pad_token_id=0,
        eos_token_id=None,
        use_cache=True,
    )
    return Olmo3ForCausalLM(config).eval().requires_grad_(False)
