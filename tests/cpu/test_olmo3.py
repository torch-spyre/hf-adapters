# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stock-HF parity across OLMo 3's sliding window and YaRN context boundary."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

from hf_adapters import hf_common, hf_olmo3
from hf_adapters.auto_spyre_model import resolve_adapter_module
from tests.cpu.conftest import _unwrap_compiled_blocks
from tests.cpu.test_adapter_cpu_accuracy import adapter_greedy_steps, hf_greedy_steps


@pytest.fixture
def model() -> Olmo3ForCausalLM:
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


def _prepare(model: Olmo3ForCausalLM) -> None:
    hf_olmo3.prepare_for_spyre(model)
    _unwrap_compiled_blocks(model)
    hf_common.set_rope_dtype(model, torch.float32)


@pytest.mark.parametrize("prompt_len", [7, 32, 139])
def test_prefill_and_decode_match_hf(model: Olmo3ForCausalLM, prompt_len: int) -> None:
    ids = torch.randint(1, model.config.vocab_size, (1, prompt_len))
    reference: list[dict[str, Any]] = hf_greedy_steps(model, ids, num_decode=4)
    _prepare(model)
    actual: list[dict[str, Any]] = adapter_greedy_steps(
        hf_olmo3._run_forward, model, ids, num_decode=4
    )
    for expected, observed in zip(reference, actual, strict=True):
        assert observed["token"] == expected["token"]
        torch.testing.assert_close(
            observed["logits"], expected["logits"], atol=2e-5, rtol=2e-5
        )


@pytest.mark.parametrize("chunk_size", [None, 64])
@torch.no_grad()
def test_batched_padded_generation_matches_hf(
    model: Olmo3ForCausalLM, chunk_size: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = torch.randint(1, model.config.vocab_size, (2, 139))
    mask = torch.ones_like(ids)
    ids[0, :68] = 0
    mask[0, :68] = 0
    kwargs: dict[str, Any] = {
        "attention_mask": mask,
        "max_new_tokens": 4,
        "do_sample": False,
        "eos_token_id": None,
    }
    expected: torch.Tensor = model.generate(ids, **kwargs)
    _prepare(model)
    # cpu:0 acts as a distinct transfer destination without requiring Spyre.
    # A base mask sent there by generate would have to return to the host.
    monkeypatch.setattr(hf_common, "DEVICE", "cpu:0")
    original_to: Callable[..., torch.Tensor] = torch.Tensor.to
    mask_transfers: list[torch.Tensor] = []

    def record_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        destination: Any = args[0] if args else kwargs.get("device")
        if tensor.ndim == 4 and destination == "cpu:0":
            mask_transfers.append(tensor)
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record_to)
    actual: torch.Tensor = hf_common.generate(
        hf_olmo3._run_forward,
        model,
        ids,
        prefill_chunk_size=chunk_size,
        **kwargs,
    )
    torch.testing.assert_close(actual, expected)
    assert not mask_transfers


def test_sliding_mask_uses_noncontiguous_cache_indices(
    model: Olmo3ForCausalLM,
) -> None:
    _prepare(model)
    batch_size: int = 2
    cache_length: int = 64
    cache_index: torch.Tensor = torch.tensor([2, 37, 41])
    input_ids: torch.Tensor = torch.ones((batch_size, 3), dtype=torch.long)
    position_ids: torch.Tensor = cache_index[None, :].expand(batch_size, -1)
    key_columns: torch.Tensor = torch.arange(cache_length)[None, None, :]
    query_coords: torch.Tensor = position_ids[:, :, None]
    base_mask: torch.Tensor = torch.zeros((batch_size, 1, 3, cache_length))
    base_mask.masked_fill_((key_columns > query_coords)[:, None], -torch.inf)
    base_mask[0, :, :, :2] = -torch.inf
    expected_sliding: torch.Tensor = base_mask.clone()
    expected_sliding.masked_fill_(
        (key_columns <= query_coords - model.config.sliding_window)[:, None],
        -torch.inf,
    )
    observed_masks: list[torch.Tensor] = []

    def record_block(
        hidden: torch.Tensor,
        freqs: torch.Tensor,
        mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observed_masks.append(mask)
        torch.testing.assert_close(indices, cache_index)
        return hidden, key_cache, value_cache

    setattr(
        model, "_spyre_compiled_blocks", [record_block] * model.config.num_hidden_layers
    )
    key_caches, value_caches = hf_common.allocate_kv_caches(
        model, batch_size, cache_length, torch.float32
    )
    hf_olmo3._run_backbone_forward(
        model, input_ids, position_ids, base_mask, key_caches, value_caches, cache_index
    )
    for layer_type, observed in zip(
        model.config.layer_types, observed_masks, strict=True
    ):
        expected: torch.Tensor = (
            expected_sliding if layer_type == "sliding_attention" else base_mask
        )
        torch.testing.assert_close(observed, expected)


def test_auto_dispatch(model: Olmo3ForCausalLM, tmp_path: Path) -> None:
    model.config.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_olmo3


@pytest.mark.parametrize("hidden_size", [128, 512])
def test_explicit_aligned_head_dim_matches_hf(
    model: Olmo3ForCausalLM, hidden_size: int
) -> None:
    config_kwargs: dict[str, Any] = model.config.to_dict()
    config_kwargs.update(hidden_size=hidden_size, head_dim=128)
    config: Olmo3Config = Olmo3Config(**config_kwargs)
    custom_model: Olmo3ForCausalLM = (
        Olmo3ForCausalLM(config).eval().requires_grad_(False)
    )
    ids: torch.Tensor = torch.randint(1, config.vocab_size, (1, 139))
    reference: list[dict[str, Any]] = hf_greedy_steps(custom_model, ids, num_decode=4)
    _prepare(custom_model)
    assert getattr(custom_model, "_spyre_decode_mask_num_heads") == 2
    actual: list[dict[str, Any]] = adapter_greedy_steps(
        hf_olmo3._run_forward, custom_model, ids, num_decode=4
    )
    for expected, observed in zip(reference, actual, strict=True):
        assert observed["token"] == expected["token"]
        torch.testing.assert_close(
            observed["logits"], expected["logits"], atol=2e-5, rtol=2e-5
        )


@pytest.mark.parametrize("hidden_size,head_dim", [(128, None), (256, 64), (384, 192)])
def test_unaligned_heads_are_rejected(hidden_size: int, head_dim: int | None) -> None:
    config_kwargs: dict[str, int] = {}
    if head_dim is not None:
        config_kwargs["head_dim"] = head_dim
    config: Olmo3Config = Olmo3Config(
        vocab_size=129,
        hidden_size=hidden_size,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        **config_kwargs,
    )
    model: Olmo3ForCausalLM = Olmo3ForCausalLM(config).eval()
    effective_head_dim: int = head_dim or hidden_size // config.num_attention_heads
    with pytest.raises(
        hf_common.SpyreUnsupportedModelError,
        match=f"head_dim={effective_head_dim} would require padding",
    ):
        hf_olmo3.prepare_for_spyre(model)
