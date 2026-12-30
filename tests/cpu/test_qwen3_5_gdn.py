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

"""CPU parity and validation tests for shared Qwen3.5 Gated DeltaNet.

Covers decision layers and Dense/MoE causal adapters, chunked prefill, decode,
padding, and convolution/recurrent cache state.
"""

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import DynamicCache, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

from hf_adapters import _qwen_commons, hf_qwen3_5, hf_qwen3_5_decision, hf_qwen3_5_moe
from hf_adapters.hf_common import BLOCK_SIZE, SpyreUnsupportedModelError
from tests._qwen_hybrid_helpers import qwen3_5_model, run_qwen3_5_chunks

SINGLE_TOKENS = 3


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _config(num_key_heads: int = 2, head_dim: int = 128) -> Qwen3_5TextConfig:
    return Qwen3_5TextConfig(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=num_key_heads,
        linear_num_value_heads=4,
        linear_key_head_dim=head_dim,
        linear_value_head_dim=head_dim,
        linear_conv_kernel_dim=4,
    )


@pytest.mark.parametrize("num_key_heads", [2, 4])
@torch.no_grad()
def test_spyre_linear_attention_matches_hf(
    monkeypatch: pytest.MonkeyPatch, num_key_heads: int
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.random.default_generator.manual_seed(794)
    config = _config(num_key_heads)
    reference = Qwen3_5DecoderLayer(config, layer_idx=0).eval()
    for name, parameter in reference.named_parameters():
        if name.endswith(("A_log", "dt_bias")) or "norm" in name:
            parameter.add_(0.1 * torch.randn_like(parameter))
    layer = Qwen3_5DecoderLayer(config, layer_idx=0).eval()
    layer.load_state_dict(reference.state_dict())
    block = hf_qwen3_5_decision._make_linear_attention_block(layer)
    constants: _qwen_commons.GDNSpyreConstants = getattr(
        layer.linear_attn, "_spyre_gdn"
    )

    length = 2 * BLOCK_SIZE + SINGLE_TOKENS
    hidden_states = torch.randn(1, length, config.hidden_size)
    output = reference(hidden_states, position_embeddings=None, attention_mask=None)
    expected = output[0] if isinstance(output, tuple) else output

    conv_state = torch.zeros(1, constants.kernel_size - 1, constants.conv_dim)
    recurrent_state = torch.zeros(
        2 * constants.num_v_heads, constants.head_v_dim, constants.head_k_dim
    )
    padding_mask = torch.ones(1, length)
    pieces = [(start, BLOCK_SIZE) for start in (0, BLOCK_SIZE)]
    pieces += [(2 * BLOCK_SIZE + step, 1) for step in range(SINGLE_TOKENS)]
    outputs = []
    for start, size in pieces:
        output, conv_state, recurrent_state = (
            hf_qwen3_5_decision._run_linear_attention_chunk(
                block,
                layer.linear_attn,
                hidden_states[:, start : start + size],
                padding_mask[:, start : start + size],
                conv_state,
                recurrent_state,
            )
        )
        outputs.append(output)
    actual = torch.cat(outputs, dim=1)

    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)


def test_spyre_linear_attention_rejects_bias() -> None:
    layer = Qwen3_5DecoderLayer(_config(), layer_idx=0)
    projection = layer.linear_attn.in_proj_z
    layer.linear_attn.in_proj_z = torch.nn.Linear(
        projection.in_features, projection.out_features, bias=True
    )
    with pytest.raises(SpyreUnsupportedModelError, match="in_proj_z has a bias"):
        hf_qwen3_5_decision._make_linear_attention_block(layer)


def test_spyre_linear_attention_rejects_partial_stick_heads() -> None:
    layer = Qwen3_5DecoderLayer(_config(head_dim=96), layer_idx=0)
    with pytest.raises(SpyreUnsupportedModelError, match="head_k_dim=96"):
        hf_qwen3_5_decision._make_linear_attention_block(layer)


@torch.no_grad()
def test_dense_qwen3_5_decodes_after_post_prepare_dtype_cast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    reference: Any = qwen3_5_model(moe=False)
    adapted: Any = copy.deepcopy(reference)
    input_ids: torch.Tensor = torch.randint(3, 128, (1, BLOCK_SIZE + 2))
    expected: torch.Tensor = reference(input_ids, use_cache=False).logits

    hf_qwen3_5.prepare_for_spyre(adapted)
    adapted.to(dtype=torch.float16)
    adapted._spyre_rope.set_dtype(torch.float16)
    actual, _, _ = run_qwen3_5_chunks(
        adapted,
        input_ids,
        torch.ones_like(input_ids, dtype=torch.bool),
        [BLOCK_SIZE, 1, 1],
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("key_heads", [1, 2])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_device_deltanet_chunks_match_native(
    monkeypatch: pytest.MonkeyPatch, moe: bool, key_heads: int, padded: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    reference: Any = qwen3_5_model(moe, key_heads=key_heads)
    adapted: Any = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    native_cache = DynamicCache(config=reference.config)
    expected: torch.Tensor = reference(
        ids,
        attention_mask=validity.long(),
        position_ids=positions,
        cache=native_cache,
        use_cache=True,
    ).logits
    adapter: Any = hf_qwen3_5_moe if moe else hf_qwen3_5
    original_qkv: Any = adapted.model.layers[0].linear_attn.in_proj_qkv
    original_z: Any = adapted.model.layers[0].linear_attn.in_proj_z
    monkeypatch.setattr(
        adapter,
        "_prepare_linear_attention_constants",
        hf_qwen3_5._prepare_spyre_linear_attention_constants,
    )
    adapter.prepare_for_spyre(adapted)
    assert adapted.model.layers[0].linear_attn.in_proj_qkv is original_qkv
    assert adapted.model.layers[0].linear_attn.in_proj_z is original_z

    def unexpected_cpu_recurrence(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Device DeltaNet must not enter the CPU convolution/recurrence")

    monkeypatch.setattr(hf_qwen3_5, "_delta_recurrence", unexpected_cpu_recurrence)
    monkeypatch.setattr(hf_qwen3_5, "_causal_conv_decode", unexpected_cpu_recurrence)
    actual, keys, values = run_qwen3_5_chunks(adapted, ids, validity, [64, 64, 1, 1, 1])
    torch.testing.assert_close(
        actual[validity], expected[validity], atol=3e-4, rtol=3e-4
    )
    for index in (0, 2):
        constants: _qwen_commons.GDNSpyreConstants = adapted.model.layers[
            index
        ].linear_attn._spyre_gdn
        native_conv: torch.Tensor | None = native_cache.get_conv_state(index)
        native_state: torch.Tensor | None = native_cache.get_recurrent_state(index)
        assert native_conv is not None and native_state is not None
        torch.testing.assert_close(
            keys[index],
            native_conv[..., -(constants.kernel_size - 1) :].transpose(1, 2),
            atol=3e-4,
            rtol=3e-4,
        )
        packed: torch.Tensor = values[index].reshape(
            2,
            ids.shape[0],
            constants.num_v_heads,
            constants.head_v_dim,
            constants.head_k_dim,
        )
        state: torch.Tensor = _qwen_commons.join_hilo(packed[0], packed[1])
        torch.testing.assert_close(
            state, native_state.transpose(-1, -2), atol=3e-4, rtol=3e-4
        )
        assert keys[index].count_nonzero() > 0
        assert values[index].count_nonzero() > 0
    repeated, _, _ = run_qwen3_5_chunks(adapted, ids, validity, [64, 64, 1, 1, 1])
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


def _token_by_token(
    linear_attn: Any,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The per-token reference: one ``gdn_token_graph`` call per chunk row."""
    constants: _qwen_commons.GDNSpyreConstants = linear_attn._spyre_gdn
    output = torch.zeros(*qkvz.shape[:2], constants.value_dim, dtype=qkvz.dtype)
    for selector in _qwen_commons.token_selectors(
        qkvz.shape[1], qkvz.dtype, qkvz.device
    ):
        output, conv_state, recurrent_state = _qwen_commons.gdn_token_graph(
            qkvz,
            ba,
            selector,
            output,
            conv_state,
            recurrent_state,
            *constants.tensors,
            **constants.static(),
        )
    return output, conv_state, recurrent_state


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("sequence_length", [BLOCK_SIZE, 37])
@pytest.mark.parametrize("round_native_activations", [False, True])
@torch.no_grad()
def test_chunk_graph_matches_token_steps(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    sequence_length: int,
    round_native_activations: bool,
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    torch.random.default_generator.manual_seed(916)
    layer = Qwen3_5DecoderLayer(_config(), layer_idx=0).eval()
    for name, parameter in layer.named_parameters():
        if name.endswith(("A_log", "dt_bias")) or "norm" in name:
            parameter.add_(0.1 * torch.randn_like(parameter))
    project, token_step, chunk_step, _, _ = (
        hf_qwen3_5_decision._make_linear_attention_block(layer)
    )
    linear_attn: Any = layer.linear_attn
    constants: _qwen_commons.GDNSpyreConstants = linear_attn._spyre_gdn
    constants.round_native_activations = round_native_activations
    hidden_states = torch.randn(batch_size, sequence_length, 256)
    padding_mask = torch.ones(batch_size, sequence_length)
    padding_mask[-1, :5] = 0
    qkvz, ba = project(hidden_states, padding_mask)
    # A seeded, non-zero state, as a later prefill chunk sees.
    conv_state = torch.randn(batch_size, constants.kernel_size - 1, constants.conv_dim)
    hi, lo = _qwen_commons.split_hilo(
        0.1
        * torch.randn(
            batch_size,
            constants.num_v_heads,
            constants.head_v_dim,
            constants.head_k_dim,
        )
    )
    recurrent_state = torch.cat((hi, lo)).reshape(
        -1, constants.head_v_dim, constants.head_k_dim
    )

    def unexpected_token_step(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A prefill chunk must not step through its rows one by one")

    actual = _qwen_commons.run_gdn_core(
        unexpected_token_step,
        chunk_step,
        linear_attn,
        qkvz,
        ba,
        conv_state,
        recurrent_state,
    )
    expected = _token_by_token(linear_attn, qkvz, ba, conv_state, recurrent_state)
    plan: _qwen_commons.GDNChunkPlan = linear_attn._spyre_gdn_plans[
        (sequence_length, qkvz.dtype, str(qkvz.device))
    ]
    assert len(plan.blocks) == -(-sequence_length // _qwen_commons.GDN_CHUNK_ROWS)

    torch.testing.assert_close(actual[0], expected[0], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    packed = [
        state.reshape(
            2,
            batch_size,
            constants.num_v_heads,
            constants.head_v_dim,
            constants.head_k_dim,
        )
        for state in (actual[2], expected[2])
    ]
    torch.testing.assert_close(
        _qwen_commons.join_hilo(packed[0][0], packed[0][1]),
        _qwen_commons.join_hilo(packed[1][0], packed[1][1]),
        atol=2e-5,
        rtol=2e-5,
    )
