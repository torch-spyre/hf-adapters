# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Small native Qwen3.5 Dense/MoE models and stateful adapter forwards."""

from typing import Any

import torch
from transformers import AutoModelForCausalLM, Qwen3_5MoeTextConfig, Qwen3_5TextConfig

from hf_adapters import hf_common, hf_qwen3_5


def qwen3_5_model(
    moe: bool, dtype: torch.dtype = torch.float32, *, key_heads: int = 1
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
        linear_key_head_dim=128,
        linear_value_head_dim=128,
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
    rotary: Any = model.model.rotary_emb
    frequencies: dict[str, torch.Tensor] = {
        name: getattr(rotary, name).clone()
        for name in ("inv_freq", "original_inv_freq")
    }
    model.to(dtype=dtype)
    for name, frequency in frequencies.items():
        setattr(rotary, name, frequency)
    return model


def run_qwen3_5_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    assert sum(chunks) == input_ids.shape[1]
    dtype: torch.dtype = next(model.parameters()).dtype
    capacity: int = hf_common.generation_cache_len(input_ids.shape[1], 1)
    prefill_capacity: int = hf_common._sdpa_compatible_kv_length(
        max(hf_common.BLOCK_SIZE, sum(size for size in chunks if size > 1))
    )
    keys, values = hf_qwen3_5._allocate_caches(
        model, input_ids.shape[0], capacity, dtype, device
    )
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    outputs: list[torch.Tensor] = []
    start: int = 0
    for size in chunks:
        query_positions: torch.Tensor = torch.arange(start, start + size)
        extent: int = prefill_capacity if size > 1 else capacity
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
        output: torch.Tensor = hf_qwen3_5._run_forward(
            model,
            input_ids[:, start : start + size].to(device),
            positions[:, start : start + size].to(device),
            mask.to(device),
            hf_common._prefill_cache_inputs(keys, prefill_capacity, size > 1),
            hf_common._prefill_cache_inputs(values, prefill_capacity, size > 1),
            query_positions.to(device),
        )
        outputs.append(output.cpu())
        start += size
    return torch.cat(outputs, dim=1)[..., : model.config.vocab_size], keys, values
