# Copyright 2025 The Torch-Spyre Authors.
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

"""Load-time weight edits on FP8 layers are exact (no network, no model).

The adapters pad attention heads to a Spyre stick and reorder Q/K rows for RoPE
while loading. On a ``SpyreFP8Linear`` these edits move FP8 bytes and their
scales together. For every scale layout the invariant is::

    dequantize(edit(fp8_layer)) == edit(dequantize(fp8_layer))     (bit-exact)

where the right-hand side is the existing dense helper. Block scales whose
blocks are split by an edit (e.g. a 64-wide head padded to 128 moves rows in
32-row chunks) are re-expressed at a finer block height instead of re-rounded.
"""

import types

import pytest
import torch
import torch.nn as nn

from hf_adapters import hf_common
from hf_adapters.quantization import SpyreFP8Linear

LAYOUTS = [
    ("tensor", None),
    ("channel", None),
    ("block", (128, 128)),
    ("block", (64, 32)),
]
LAYOUT_IDS = ["tensor", "channel", "block128", "block64x32"]

# (n_heads, orig_head_dim, padded_head_dim)
HEAD_PADS = [(4, 64, 128), (3, 96, 128), (8, 32, 64), (2, 80, 128)]
HEAD_IDS = [f"{n}x{o}to{p}" for n, o, p in HEAD_PADS]


def _fp8(out_f, in_f, granularity, block_size, bias=True, seed=0):
    torch.manual_seed(seed)
    linear = nn.Linear(in_f, out_f, bias=bias)
    with torch.no_grad():
        linear.weight.mul_(torch.rand(out_f, 1) * 4)  # varied row magnitudes
    return SpyreFP8Linear.from_linear(linear, granularity, block_size)


def _dense(fp8):
    linear = nn.Linear(fp8.in_features, fp8.out_features, bias=fp8.bias is not None)
    linear.weight = nn.Parameter(fp8.dequantize(torch.float32), requires_grad=False)
    if fp8.bias is not None:
        linear.bias = nn.Parameter(fp8.bias.detach().float().clone())
    return linear


def _assert_same(fp8_result, dense_result):
    assert isinstance(fp8_result, SpyreFP8Linear)
    assert fp8_result.qweight.dtype == torch.uint8
    assert (fp8_result.out_features, fp8_result.in_features) == tuple(
        dense_result.weight.shape
    )
    assert torch.equal(fp8_result.dequantize(torch.float32), dense_result.weight)
    if dense_result.bias is None:
        assert fp8_result.bias is None
    else:
        assert torch.equal(fp8_result.bias.float(), dense_result.bias)


@pytest.mark.parametrize(("n", "orig", "padded"), HEAD_PADS, ids=HEAD_IDS)
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_pad_output_heads(granularity, block_size, n, orig, padded):
    fp8 = _fp8(n * orig, 256, granularity, block_size)
    _assert_same(
        hf_common._pad_proj_output_simple(fp8, n, orig, padded),
        hf_common._pad_proj_output_simple(_dense(fp8), n, orig, padded),
    )


@pytest.mark.parametrize(("n", "orig", "padded"), HEAD_PADS, ids=HEAD_IDS)
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_pad_input_heads(granularity, block_size, n, orig, padded):
    fp8 = _fp8(256, n * orig, granularity, block_size)
    _assert_same(
        hf_common._pad_proj_input_simple(fp8, n, orig, padded),
        hf_common._pad_proj_input_simple(_dense(fp8), n, orig, padded),
    )


@pytest.mark.parametrize(("n", "orig", "padded"), HEAD_PADS, ids=HEAD_IDS)
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_pad_qk_for_rope(granularity, block_size, n, orig, padded):
    fp8 = _fp8(n * orig, 256, granularity, block_size)
    _assert_same(
        hf_common.pad_qk_proj_for_rope(fp8, n, orig, padded),
        hf_common.pad_qk_proj_for_rope(_dense(fp8), n, orig, padded),
    )


@pytest.mark.parametrize(
    ("head_dim", "rope_dim"), [(96, 64), (128, 96), (64, 16)], ids=str
)
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_permute_for_rope_in_place(granularity, block_size, head_dim, rope_dim):
    n_heads = 4
    fp8 = _fp8(n_heads * head_dim, 256, granularity, block_size)
    dense = _dense(fp8)
    perm = hf_common.rope_dim_permutation(head_dim, rope_dim)
    module_id = id(fp8)
    hf_common.permute_proj_for_rope(fp8, n_heads, head_dim, perm)
    hf_common.permute_proj_for_rope(dense, n_heads, head_dim, perm)
    assert id(fp8) == module_id  # edited in place
    _assert_same(fp8, dense)


@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_pad_attention_heads_keeps_modules(granularity, block_size):
    """The full helper: Q/K interleave-padded, V/O end-padded, modules kept."""
    hidden, n_heads, n_kv, orig, padded = 256, 4, 2, 64, 128

    def attn_of(make):
        return types.SimpleNamespace(
            q_proj=make(n_heads * orig, hidden, 1),
            k_proj=make(n_kv * orig, hidden, 2),
            v_proj=make(n_kv * orig, hidden, 3),
            o_proj=make(hidden, n_heads * orig, 4),
            head_dim=orig,
        )

    fp8_attn = attn_of(
        lambda o, i, seed: _fp8(o, i, granularity, block_size, bias=False, seed=seed)
    )
    dense_attn = types.SimpleNamespace(
        **{
            k: (_dense(v) if isinstance(v, SpyreFP8Linear) else v)
            for k, v in vars(fp8_attn).items()
        }
    )
    ids_before = {
        k: id(getattr(fp8_attn, k)) for k in ("q_proj", "k_proj", "v_proj", "o_proj")
    }

    for attn in (fp8_attn, dense_attn):
        hf_common.pad_attention_heads(
            types.SimpleNamespace(),
            [types.SimpleNamespace(self_attn=attn)],
            orig,
            padded,
            n_heads,
            n_kv,
        )

    for name, before in ids_before.items():
        assert id(getattr(fp8_attn, name)) == before
        _assert_same(getattr(fp8_attn, name), getattr(dense_attn, name))
    assert fp8_attn.head_dim == padded


def test_block_scales_refine_only_as_needed():
    # 64-wide heads are half a 128-row block: every padded head still draws
    # from a single block, so Llama-style 64 -> 128 padding keeps 128x128.
    fp8 = _fp8(4 * 64, 256, "block", (128, 128))
    assert hf_common.pad_qk_proj_for_rope(fp8, 4, 64, 128).block_size == (128, 128)
    assert hf_common._pad_proj_output_simple(fp8, 4, 64, 128).block_size == (
        128,
        128,
    )
    # 96-wide heads straddle 128-row blocks (head 1 = rows 96..191): the scale
    # grid is re-expressed at gcd(96, 128) = 32 rows.
    fp8 = _fp8(3 * 96, 256, "block", (128, 128))
    assert hf_common._pad_proj_output_simple(fp8, 3, 96, 128).block_size == (
        32,
        128,
    )
    # A block-aligned row selection keeps the original grid untouched.
    kept = fp8.select_rows(torch.arange(3 * 96))
    assert kept.block_size == (128, 128)
    assert torch.equal(kept.weight_scale, fp8.weight_scale)


def test_scale_overhead_stays_small():
    """Refined block scales stay a few percent of the FP8 weight bytes."""
    fp8 = _fp8(32 * 96, 3072, "block", (128, 128))  # Phi-3: 48-row halves -> 16
    padded = hf_common.pad_qk_proj_for_rope(fp8, 32, 96, 128)
    assert padded.block_size == (16, 128)
    weight_bytes = padded.qweight.numel()
    scale_bytes = padded.weight_scale.numel() * padded.weight_scale.element_size()
    assert scale_bytes / weight_bytes < 0.05


def test_select_rows_zero_rows_and_bias():
    fp8 = _fp8(64, 128, "channel", None)
    out = fp8.select_rows(torch.tensor([3, -1, 0, -1]))
    w = out.dequantize(torch.float32)
    ref = fp8.dequantize(torch.float32)
    assert torch.equal(w[0], ref[3]) and torch.equal(w[2], ref[0])
    assert not w[1].any() and not w[3].any()
    assert out.bias[1] == 0 and out.bias[3] == 0
