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

"""Dense Nemotron-H: independent Mamba-2, NoPE attention and MLP blocks."""

import torch

from hf_adapters import _mamba2, _recurrent, hf_common
from hf_adapters.hf_common import BLOCK_SIZE, get_backbone


def _allocate_caches(model, batch_size, max_cache_len, dtype, device):
    keys, values = [], []
    # MLP blocks have no state. Keep slots aligned with the HF layer indices.
    unused = torch.zeros(1, device=device, dtype=dtype)
    for layer in get_backbone(model).layers:
        mixer = layer.mixer
        if layer.block_type == "linear_attention":
            key, value = _mamba2.allocate_state(mixer, batch_size, dtype, device)
        elif layer.block_type == "full_attention":
            heads = mixer.k_proj.weight.shape[0] // mixer.head_dim
            shape = (batch_size, heads, max_cache_len, mixer.head_dim, dtype, device)
            key = hf_common.allocate_kv_cache_tensor(*shape)
            value = hf_common.allocate_kv_cache_tensor(*shape)
        else:
            key = value = unused
        keys.append(key)
        values.append(value)
    return keys, values


def _make_compiled_block(layer):
    mixer, norm = layer.mixer, layer.norm
    if layer.block_type == "mlp":

        def mlp(h):
            return h + mixer(norm(h))

        return torch.compile(mlp, dynamic=False, fullgraph=True)

    if layer.block_type == "full_attention":
        attend = hf_common.DenseAttention(mixer.scaling)

        def attention(h, mask, key, value, index):
            batch, length, _ = h.shape
            x = norm(h)
            shape = (batch, length, -1, mixer.head_dim)
            q = mixer.q_proj(x).view(shape).transpose(1, 2)
            k = mixer.k_proj(x).view(shape).transpose(1, 2)
            v = mixer.v_proj(x).view(shape).transpose(1, 2)
            y, key, value = attend(q, k, v, mask, key, value, index)
            y = y.transpose(1, 2).reshape(batch, length, -1)
            return h + mixer.o_proj(y), key, value

        return torch.compile(attention, dynamic=False, fullgraph=True)

    _mamba2.prepare_mixer(mixer, hf_common.DEVICE)

    def project(h, mask):
        valid = mask.unsqueeze(-1)
        dtype = _recurrent.core_dtype(h.dtype)
        return mixer.in_proj(norm(h) * valid).to(dtype), valid.to(dtype)

    def finish(h, projected, output):
        gate = projected[:, :, : mixer.intermediate_size]
        return h + mixer.out_proj(mixer.norm(output, gate).to(h.dtype))

    def decode(projected, valid, history, state):
        # Keep the grouped recurrence separate from gated RMSNorm. Fusing
        # them corrupts the first decode output on Nemotron-H 4B (48459455).
        output, new_history, new_state = _mamba2.token_step(
            projected, valid, history, state, *mixer._spyre_constants
        )
        history.copy_(new_history)
        state.copy_(new_state)
        return output

    return (
        torch.compile(project, dynamic=False, fullgraph=True),
        torch.compile(finish, dynamic=False, fullgraph=True),
        torch.compile(decode, dynamic=False, fullgraph=True),
    )


def _run_backbone_forward(
    model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
):
    backbone = get_backbone(model)
    h, mask = model._spyre_prepare_inputs(input_ids, attn_mask)
    h = hf_common.to_default_device_layout(h)
    for i, layer in enumerate(backbone.layers):
        block = model._spyre_compiled_blocks[i]
        if layer.block_type == "mlp":
            h = block(h)
        elif layer.block_type == "full_attention":
            h, key_caches[i], value_caches[i] = block(
                h, attn_mask, key_caches[i], value_caches[i], cache_index
            )
        else:
            project, finish, decode = block
            projected, valid = project(h, mask)
            if h.shape[1] == 1:
                output = decode(projected, valid, key_caches[i], value_caches[i])
            else:
                output = _mamba2.run_scan(
                    layer.mixer, projected, valid, key_caches[i], value_caches[i]
                )
            # Two-stick heads leave the scan in a split layout that the
            # gated norm's fp32 conversion cannot consume on Spyre.
            if layer.mixer.head_dim > BLOCK_SIZE:
                output = hf_common.to_default_device_layout(output)
            h = finish(h, projected, output)
    return backbone.norm_f(h)


def _run_forward(
    model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
):
    h = _run_backbone_forward(
        model, input_ids, position_ids, attn_mask, key_caches, value_caches, cache_index
    )
    return hf_common.run_lm_head(model, h)


def prepare_for_spyre(model):
    cfg = model.config
    if (
        set(cfg.layer_types) - {"linear_attention", "full_attention", "mlp"}
        or cfg.sliding_window
        or cfg.num_nextn_predict_layers
    ):
        raise hf_common.SpyreUnsupportedModelError(
            "Nemotron-H requires dense layers and full-context attention"
        )
    backbone = get_backbone(model)
    # For Lumi-Embed the backbone is the model that owns this closure.
    embeddings = backbone.embeddings

    def prepare_inputs(input_ids, attn_mask):
        return embeddings(input_ids), hf_common.query_validity_mask(attn_mask)

    model._spyre_prepare_inputs = torch.compile(
        prepare_inputs, dynamic=False, fullgraph=True
    )
    model._spyre_cache_allocator = _allocate_caches
    model._spyre_prefill_chunk_size = BLOCK_SIZE
    model._spyre_chunked_embeddings = True
    model._spyre_head_dim = cfg.head_dim
    backbone.norm_f.compile(dynamic=False, fullgraph=True)
    hf_common.prepare_lm_head_for_spyre(model)
    model._spyre_compiled_blocks = [
        _make_compiled_block(layer) for layer in backbone.layers
    ]
