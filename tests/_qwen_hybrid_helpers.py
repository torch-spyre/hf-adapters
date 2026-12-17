# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Small stock Qwen3.5 / Qwen4 hybrid models and stateful chunked adapter forwards.

Shared by the CPU (``tests/cpu``) and Spyre (``tests/spyre``) Qwen tests.
"""

from types import ModuleType
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
)

from hf_adapters import hf_common, hf_qwen3_5, hf_qwen4_moe


def _keep_fp32_rotary(model: Any, dtype: torch.dtype) -> None:
    """Cast ``model`` to ``dtype`` while keeping FP32 rotary buffers, as from_pretrained does."""
    rotary: Any = model.model.rotary_emb
    frequencies: dict[str, torch.Tensor] = {
        name: getattr(rotary, name).clone()
        for name in ("inv_freq", "original_inv_freq")
    }
    torch.nn.Module.to(model, dtype=dtype)
    for name, frequency in frequencies.items():
        setattr(rotary, name, frequency)


def qwen3_5_model(
    moe: bool,
    dtype: torch.dtype = torch.float32,
    *,
    key_heads: int = 1,
    key_head_dim: int = 128,
    value_head_dim: int = 128,
) -> Any:
    torch.random.default_generator.manual_seed(351)
    config_type: Any = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    config: Any = config_type(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=2,
        linear_key_head_dim=key_head_dim,
        linear_value_head_dim=value_head_dim,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        eos_token_id=2,
        pad_token_id=0,
    )
    model: Any = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or name.endswith(("A_log", "dt_bias")):
                parameter.add_(0.05 * torch.randn_like(parameter))
    _keep_fp32_rotary(model, dtype)
    return model


def qwen4_config() -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=3,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[1],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        eos_token_id=2,
        pad_token_id=0,
    )


def qwen4_model(
    dtype: torch.dtype = torch.float32, *, indexer_budget: int | None = None
) -> Qwen4MoeForCausalLM:
    # These are CPU reference weights. Global seeding initializes Spyre too,
    # making CPU torchrun workers contend for the pod's devices.
    torch.random.default_generator.manual_seed(867)
    config: Qwen4MoeTextConfig = qwen4_config()
    if indexer_budget is not None:
        config.indexer_budget = indexer_budget
    config._attn_implementation = "sdpa"
    model: Qwen4MoeForCausalLM = Qwen4MoeForCausalLM(config)
    model.eval()
    _keep_fp32_rotary(model, dtype)
    with torch.no_grad():
        # Nonzero learned norm offsets exercise grouping and cast boundaries.
        for name, parameter in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.add_(0.05 * torch.randn_like(parameter))
    model.requires_grad_(False)
    return model


def _run_chunks(
    adapter: ModuleType,
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    device: str,
) -> tuple[torch.Tensor, list[Any], list[Any]]:
    """Run ``input_ids`` through ``adapter`` as chunked prefill (size > 1) / decode (size 1)."""
    assert sum(chunks) == input_ids.shape[1]
    dtype: torch.dtype = next(model.parameters()).dtype
    capacity: int = hf_common.generation_cache_len(input_ids.shape[1], 1)
    prefill_capacity: int = hf_common._sdpa_compatible_kv_length(
        max(hf_common.BLOCK_SIZE, sum(size for size in chunks if size > 1))
    )
    keys: list[Any]
    values: list[Any]
    keys, values = adapter._allocate_caches(
        model, input_ids.shape[0], capacity, dtype, device
    )
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    outputs: list[torch.Tensor] = []
    start: int = 0
    for size in chunks:
        prefill: bool = size > 1
        query_positions: torch.Tensor = torch.arange(start, start + size)
        extent: int = prefill_capacity if prefill else capacity
        key_positions: torch.Tensor = torch.arange(extent)
        valid_keys: torch.Tensor = torch.nn.functional.pad(
            validity[:, :extent], (0, max(0, extent - validity.shape[1])), value=False
        )
        allowed: torch.Tensor = (
            (key_positions[None, :] <= query_positions[:, None])[None]
            & valid_keys[:, None, :]
            & validity[:, start : start + size, None]
        )
        mask: torch.Tensor = torch.where(
            allowed[:, None], 0.0, torch.finfo(torch.float16).min / 2
        ).to(dtype)
        output: torch.Tensor = adapter._run_forward(
            model,
            input_ids[:, start : start + size].to(device),
            positions[:, start : start + size].to(device),
            mask.to(device),
            hf_common._prefill_cache_inputs(keys, prefill_capacity, prefill),
            hf_common._prefill_cache_inputs(values, prefill_capacity, prefill),
            query_positions.to(device),
        )
        outputs.append(output.cpu())
        start += size
    return torch.cat(outputs, dim=1)[..., : model.config.vocab_size], keys, values


def run_qwen3_5_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    return _run_chunks(hf_qwen3_5, model, input_ids, validity, chunks, device)


def run_qwen4_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[hf_qwen4_moe.CacheEntry], list[hf_qwen4_moe.CacheEntry]]:
    return _run_chunks(hf_qwen4_moe, model, input_ids, validity, chunks, device)
