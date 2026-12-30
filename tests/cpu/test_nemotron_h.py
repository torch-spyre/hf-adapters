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

"""Nemotron-H: compare a padded, chunked generation against stock Transformers."""

import pytest
import torch
from transformers import (
    DynamicCache,
    NemotronHConfig,
    NemotronHForCausalLM,
    NemotronHModel,
)

from hf_adapters import _recurrent, hf_common, hf_nemotron_h


def _config(head_dim, *, mamba_heads=6, groups=2, query_heads=2):
    return NemotronHConfig(
        hidden_size=128,
        intermediate_size=256,
        layers_block_type=[
            "linear_attention",
            "mlp",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        num_attention_heads=query_heads,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=256,
        mamba_num_heads=mamba_heads,
        mamba_head_dim=head_dim,
        ssm_state_size=128,
        n_groups=groups,
        chunk_size=64,
    )


# The scaled Nano case also exercises unpadded time projections,
# eight independent Mamba groups, and five query heads per KV head.
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_config(64), id="full-stick"),
        pytest.param(_config(80), id="padded-heads-and-time"),
        pytest.param(_config(80, mamba_heads=64, groups=8, query_heads=5), id="nano"),
    ],
)
@torch.no_grad()
def test_grouped_prefill_then_decode(force_eager, config):
    torch.random.default_generator.manual_seed(42)
    head_dim = config.mamba_head_dim
    model = NemotronHForCausalLM(config).eval()
    for layer in model.model.layers:
        if layer.block_type == "linear_attention":
            layer.mixer.conv1d.bias.uniform_(-0.2, 0.2)
            layer.mixer.dt_bias.fill_(-3)
    ids = torch.randint(1, 256, (2, 130))
    offsets = torch.tensor([61, 5])
    caches = [DynamicCache(config=config) for _ in offsets]
    expected = [
        model(ids[i : i + 1, offset:], use_cache=True, cache=caches[i]).logits[0]
        for i, offset in enumerate(offsets)
    ]
    hf_nemotron_h.prepare_for_spyre(model)
    keys, values = hf_common.allocate_kv_caches(model, 2, 192, torch.float32)
    chunks = []
    for start, length in [(0, 64), (64, 64), (128, 1), (129, 1)]:
        mask = hf_common.build_prefill_mask(
            2, length, 192, offsets, torch.float32, query_start=start
        )
        index = hf_common.make_cache_index(start, length)
        logits = hf_nemotron_h._run_forward(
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
        for layer_index, kind in enumerate(config.layer_types):
            if kind == "full_attention":
                # Each attention block writes only to its own KV slots.
                layer = caches[i].layers[layer_index]
                for slots, reference in ((keys, layer.keys), (values, layer.values)):
                    torch.testing.assert_close(
                        slots[layer_index][i, :, offset : ids.size(1)],
                        reference[0],
                        atol=2e-5,
                        rtol=1e-4,
                    )
            if kind != "linear_attention":
                continue
            conv = caches[i].get_conv_state(layer_index)
            state = caches[i].get_recurrent_state(layer_index)
            assert conv is not None and state is not None
            heads = config.mamba_num_heads
            history = keys[layer_index][i]
            bc_width = 2 * config.n_groups * config.ssm_state_size
            x = history[:, :-bc_width].reshape(3, heads, -1)
            actual_conv = torch.cat(
                (x[:, :, :head_dim].flatten(1), history[:, -bc_width:]), dim=1
            )
            torch.testing.assert_close(
                actual_conv, conv[0, :, -3:].T, atol=2e-5, rtol=1e-4
            )
            packed = values[layer_index].reshape(
                2, len(offsets), heads, -1, config.ssm_state_size
            )
            actual_state = _recurrent.join_hilo(packed[0, i], packed[1, i])
            torch.testing.assert_close(
                actual_state[:, :head_dim], state[0], atol=2e-5, rtol=1e-4
            )


def test_embedding_backbone_freed_by_refcount():
    from tests.cpu.test_load_cpu import _assert_freed_by_refcount

    def load():
        model = NemotronHModel(_config(80)).eval()
        hf_nemotron_h.prepare_for_spyre(model)
        return model

    _assert_freed_by_refcount(load)


@torch.no_grad()
def test_chunked_embeddings(force_eager):
    torch.random.default_generator.manual_seed(43)
    model = NemotronHModel(_config(80)).eval()
    ids = torch.randint(1, 256, (3, 137))
    # Last-token pooling can land in any chunk, even in a single batch.
    spans = [slice(0, 13), slice(0, 95), slice(7, 137)]
    mask = torch.zeros_like(ids)
    expected = []
    for i, span in enumerate(spans):
        mask[i, span] = 1
        expected.append(
            model(ids[i : i + 1, span], use_cache=False).last_hidden_state[0]
        )
    hf_nemotron_h.prepare_for_spyre(model)
    actual = hf_common.prefill_embed(
        hf_nemotron_h._run_backbone_forward, model, ids, mask
    )
    assert actual.shape[:2] == ids.shape
    for i, span in enumerate(spans):
        torch.testing.assert_close(actual[i, span], expected[i], atol=2e-5, rtol=1e-4)
