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

"""Granite-H: compare a padded, chunked generation against stock Transformers."""

import pytest
import torch
from transformers import (
    DynamicCache,
    GraniteMoeHybridConfig,
    GraniteMoeHybridForCausalLM,
)

from hf_adapters import _mamba2, _qwen_commons, hf_common, hf_granitemoehybrid


@pytest.mark.parametrize("head_dim", [32, 64])
@torch.no_grad()
def test_hybrid_prefill_then_decode(force_eager, head_dim):
    torch.random.default_generator.manual_seed(42)
    config = GraniteMoeHybridConfig(
        hidden_size=128,
        intermediate_size=256,
        shared_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_local_experts=0,
        num_experts_per_tok=0,
        vocab_size=256,
        layer_types=["mamba", "attention", "mamba"],
        mamba_n_heads=256 // head_dim,
        mamba_d_head=head_dim,
        mamba_d_state=128,
        mamba_chunk_size=64,
        position_embedding_type="nope",
        attention_multiplier=0.125,
        embedding_multiplier=4.0,
        residual_multiplier=0.5,
        logits_scaling=2.0,
    )
    model = GraniteMoeHybridForCausalLM(config).eval()
    for layer in model.model.layers:
        if layer.mamba is not None:
            layer.mamba.conv1d.bias.uniform_(-0.2, 0.2)
            layer.mamba.dt_bias.fill_(-3)
    ids = torch.randint(1, 256, (2, 130))
    offsets = torch.tensor([61, 5])
    caches = [DynamicCache(config=config) for _ in offsets]
    expected = [
        model(ids[i : i + 1, offset:], use_cache=True, cache=caches[i]).logits[0]
        for i, offset in enumerate(offsets)
    ]
    hf_granitemoehybrid.prepare_for_spyre(model)
    keys, values = hf_common.allocate_kv_caches(model, 2, 192, torch.float32)
    chunks = []
    for start, length in [(0, 64), (64, 64), (128, 1), (129, 1)]:
        mask = hf_common.build_prefill_mask(
            2, length, 192, offsets, torch.float32, query_start=start
        )
        index = hf_common.make_cache_index(start, length)
        logits = hf_granitemoehybrid._run_forward(
            model,
            ids[:, start : start + length],
            index[None, :],
            mask,
            keys.copy(),
            values.copy(),
            index,
        )
        chunks.append(logits[:, :, : config.vocab_size])
    actual = torch.cat(chunks, dim=1)
    for i, offset in enumerate(offsets):
        torch.testing.assert_close(
            actual[i, offset:], expected[i], atol=2e-5, rtol=1e-4
        )
        for layer_index in (0, 2):
            conv = caches[i].get_conv_state(layer_index)
            state = caches[i].get_recurrent_state(layer_index)
            assert conv is not None and state is not None
            copies = 64 // head_dim
            history = conv[0, :, -3:].T
            expected_history = torch.cat(
                (history[:, :256].repeat_interleave(copies, dim=1), history[:, 256:]),
                dim=1,
            )
            torch.testing.assert_close(
                keys[layer_index][i], expected_history, atol=2e-5, rtol=1e-4
            )
            expected_state = state[0].repeat_interleave(copies, dim=1)
            packed = values[layer_index].reshape(2, len(offsets), *expected_state.shape)
            actual_state = _qwen_commons.join_hilo(packed[0, i], packed[1, i])
            torch.testing.assert_close(
                actual_state, expected_state, atol=2e-5, rtol=1e-4
            )


@pytest.mark.parametrize(
    ("heads", "groups"), [(16, 1), (4, 3)], ids=["sub-stick", "uneven-groups"]
)
def test_unsupported_granite_mixer(heads, groups):
    config = GraniteMoeHybridConfig(
        hidden_size=128,
        num_hidden_layers=1,
        num_local_experts=0,
        shared_intermediate_size=256,
        mamba_n_heads=heads,
        mamba_d_head=256 // heads,
        mamba_n_groups=groups,
        mamba_d_state=128,
        vocab_size=256,
        num_attention_heads=2,
    )
    mixer = GraniteMoeHybridForCausalLM(config).model.layers[0].mamba
    with pytest.raises(hf_common.SpyreUnsupportedModelError, match="Mamba-2"):
        _mamba2.prepare_mixer(mixer, "cpu")
