# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen4 hybrid decoding against stock HF, without downloading checkpoint weights."""

from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe")
from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from hf_adapters import hf_qwen4_moe
from hf_adapters.auto_spyre_model import (
    CONFIG_TO_ADAPTER_MODULE_MAPPING,
    AutoSpyreModelForCausalLM,
    resolve_adapter_module,
)
from hf_adapters.hf_common import BLOCK_SIZE, allocate_kv_caches, make_cache_index


def _eager(function: Any, **kwargs: Any) -> Any:
    return function


def _config(gate: str = "sigmoid", normalize_router: bool = True) -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        norm_topk_prob=normalize_router,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type=gate,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
        max_position_embeddings=512,
        eos_token_id=1,
        pad_token_id=0,
    )


def _mask(validity: torch.Tensor, start: int, length: int) -> torch.Tensor:
    query = torch.arange(start, start + length)
    keys = torch.arange(validity.shape[1])
    allowed = keys[None, :] <= query[:, None]
    allowed = allowed[None] & validity[:, None, :].bool()
    allowed = allowed & validity[:, start : start + length, None].bool()
    return (
        torch.zeros_like(allowed, dtype=torch.float32)
        .masked_fill(~allowed, -torch.inf)
        .unsqueeze(1)
    )


@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
@pytest.mark.parametrize("normalize_router", [True, False])
@torch.no_grad()
def test_hybrid_chunked_prefill_decode_matches_stock(
    monkeypatch: pytest.MonkeyPatch, gate: str, normalize_router: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.manual_seed(794)
    config = _config(gate, normalize_router)
    reference = Qwen4MoeForCausalLM(config).eval()
    for name, parameter in reference.named_parameters():
        if "norm" in name or name.endswith(("A_log", "dt_bias")):
            parameter.add_(0.03 * torch.randn_like(parameter))
    model = Qwen4MoeForCausalLM(config).eval()
    model.load_state_dict(reference.state_dict())
    length = 2 * BLOCK_SIZE + 3
    ids = torch.randint(2, config.vocab_size, (2, length))
    ids[:, 51:53] = config.eos_token_id
    validity = torch.ones_like(ids)
    validity[0, :3] = 0
    validity[1, :19] = 0
    # An internal masked token exercises valid-token compression and PLE reset.
    validity[0, 72] = 0
    positions = (validity.cumsum(-1) - 1).clamp_min(0)
    expected = reference(
        input_ids=ids, attention_mask=validity, position_ids=positions, use_cache=False
    ).logits

    hf_qwen4_moe.prepare_for_spyre(model)
    keys, values = allocate_kv_caches(model, 2, length, torch.float32, device="cpu")
    # The common prefill loop shallow-copies its cache lists; side state must
    # survive this, and decode must still see the same state and KV contents.
    prefill_keys = list(keys)
    prefill_values = list(values)
    outputs: list[torch.Tensor] = []
    pieces = [(0, BLOCK_SIZE), (BLOCK_SIZE, BLOCK_SIZE)]
    pieces += [(2 * BLOCK_SIZE + step, 1) for step in range(3)]
    for start, size in pieces:
        outputs.append(
            hf_qwen4_moe._run_forward(
                model,
                ids[:, start : start + size],
                positions[:, start : start + size],
                _mask(validity, start, size),
                prefill_keys if size > 1 else keys,
                prefill_values if size > 1 else values,
                make_cache_index(start, size, "cpu"),
            )
        )
    actual = torch.cat(outputs, dim=1)
    # The sequential fp32 delta rule changes reduction order from HF's chunked
    # triangular solve; check tight logit parity and exact greedy choices.
    torch.testing.assert_close(
        actual[validity.bool()], expected[validity.bool()], atol=8e-5, rtol=2e-4
    )
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.argmax(-1)[validity.bool()], expected.argmax(-1)[validity.bool()]
    )


@torch.no_grad()
def test_auto_loader_preserves_sharded_ngram_weights_and_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.manual_seed(79)
    reference = Qwen4MoeForCausalLM(_config()).eval()
    reference.save_pretrained(tmp_path)
    # Mimic the multimodal checkpoint's language_model prefix without loading
    # a vision tower. Native HF conversion also concatenates n-gram shards.
    from safetensors.torch import load_file, save_file

    weights = load_file(str(tmp_path / "model.safetensors"))
    renamed = {
        (
            name.replace("model.", "model.language_model.", 1)
            if name.startswith("model.")
            else name
        ): tensor
        for name, tensor in weights.items()
    }
    save_file(renamed, str(tmp_path / "model.safetensors"))
    composite = Qwen4MoeConfig(text_config=reference.config.to_dict())
    composite.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_qwen4_moe
    assert CONFIG_TO_ADAPTER_MODULE_MAPPING[Qwen4MoeTextConfig] is hf_qwen4_moe
    ids = torch.tensor([[17, 28, 1, 39, 41]])
    expected = reference.generate(ids, do_sample=False, max_new_tokens=4)
    model = AutoSpyreModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    actual = model.generate(ids, do_sample=False, max_new_tokens=4)
    torch.testing.assert_close(actual, expected)
    # A second request must allocate fresh n-gram, convolution and sparse state.
    torch.testing.assert_close(
        model.generate(ids, do_sample=False, max_new_tokens=4), expected
    )


def test_cache_rejects_discontinuous_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    model = Qwen4MoeForCausalLM(_config()).eval()
    hf_qwen4_moe.prepare_for_spyre(model)
    keys, values = allocate_kv_caches(model, 1, BLOCK_SIZE, torch.float32, device="cpu")
    ids = torch.tensor([[17]])
    with pytest.raises(ValueError, match="contiguous"):
        hf_qwen4_moe._run_forward(
            model,
            ids,
            torch.zeros_like(ids),
            torch.zeros(1, 1, 1, BLOCK_SIZE),
            keys,
            values,
            make_cache_index(1, 1, "cpu"),
        )
