"""LFM3 parity across convolution sticks and the sliding-attention boundary."""

import pytest
import torch
from transformers import Lfm3Config, Lfm3ForCausalLM

from hf_adapters import hf_lfm3
from hf_adapters.hf_common import (
    allocate_kv_caches,
    build_decode_mask,
    build_prefill_mask,
    make_cache_index,
    set_rope_dtype,
)


@pytest.mark.usefixtures("force_eager")
@pytest.mark.parametrize("chunk_size", [64, 128])
@torch.no_grad()
def test_lfm3_prefill_and_cached_decode(chunk_size: int) -> None:
    torch.manual_seed(81)
    config = Lfm3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        layer_types=["conv", "full_attention", "sliding_attention", "conv"],
        num_attention_heads=2,
        num_key_value_heads=1,
        sliding_window=64,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1e6,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        },
    )
    model = Lfm3ForCausalLM(config).eval().requires_grad_(False)
    batch_size = 2
    prefill_length = 128
    cache_length = 192
    input_ids = torch.randint(3, config.vocab_size, (batch_size, prefill_length + 8))
    offsets = torch.tensor([66, 0])
    positions = torch.arange(input_ids.shape[1])
    keep = positions[None, :] >= offsets[:, None]
    input_ids = input_ids.masked_fill(~keep, 0)
    position_ids = (positions[None, :] - offsets[:, None]).clamp_min(0)
    expected: torch.Tensor = model(
        input_ids, attention_mask=keep, position_ids=position_ids, use_cache=False
    ).logits
    hf_lfm3.prepare_for_spyre(model)
    set_rope_dtype(model, torch.float32)
    keys, values = allocate_kv_caches(model, batch_size, cache_length, torch.float32)
    prefill_keys = list(keys)
    prefill_values = list(values)
    for start in range(0, prefill_length, chunk_size):
        stop = start + chunk_size
        mask = build_prefill_mask(
            batch_size,
            chunk_size,
            cache_length,
            offsets,
            torch.float32,
            query_start=start,
        )
        observed = hf_lfm3._run_forward(
            model,
            input_ids[:, start:stop],
            position_ids[:, start:stop],
            mask,
            prefill_keys,
            prefill_values,
            make_cache_index(start, chunk_size),
        )
        valid = keep[:, start:stop]
        torch.testing.assert_close(
            observed[valid], expected[:, start:stop][valid], atol=5e-5, rtol=5e-5
        )
    for start in range(prefill_length, input_ids.shape[1]):
        stop = start + 1
        mask = build_decode_mask(
            batch_size, cache_length, start, offsets, torch.float32
        )
        observed = hf_lfm3._run_forward(
            model,
            input_ids[:, start:stop],
            position_ids[:, start:stop],
            mask,
            keys,
            values,
            make_cache_index(start, 1),
        )
        torch.testing.assert_close(
            observed, expected[:, start:stop], atol=5e-5, rtol=5e-5
        )
