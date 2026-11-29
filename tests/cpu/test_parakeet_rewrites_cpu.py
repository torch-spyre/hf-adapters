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

"""Op-level checks: each Spyre rewrite in ``hf_parakeet`` equals the stock HF op.

No checkpoint download: the layer tests build a tiny random ``ParakeetEncoder``
config and compare the patched modules against untouched copies in fp32.
"""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import ParakeetEncoderConfig
from transformers.models.parakeet.modeling_parakeet import (
    ParakeetEncoderAttention,
    ParakeetEncoderBlock,
    ParakeetEncoderRelPositionalEncoding,
)

from hf_adapters import hf_parakeet

HIDDEN, HEADS, T = 128, 2, 20


def _tiny_config() -> ParakeetEncoderConfig:
    cfg = ParakeetEncoderConfig(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        intermediate_size=4 * HIDDEN,
        num_hidden_layers=1,
        conv_kernel_size=9,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
    )
    cfg._attn_implementation = "eager"
    return cfg


def _positions(cfg: ParakeetEncoderConfig, h: torch.Tensor):
    """Stock relative-position table [1, 2T-1, H], and the copy padded to a stick multiple."""
    pos = ParakeetEncoderRelPositionalEncoding(cfg)(h)
    padded = F.pad(
        pos, (0, 0, 0, hf_parakeet._padded_pos_len(h.shape[1]) - pos.shape[1])
    )
    return pos, padded


class _ShiftHolder(nn.Module):
    """Stands in for the encoder that owns the shared one-hot shift table."""

    def __init__(self, seq_len: int):
        super().__init__()
        self.register_buffer("_spyre_rel_shift", hf_parakeet._rel_shift_table(seq_len))


@pytest.mark.parametrize(
    "seq_len,expected", [(1, 64), (32, 64), (33, 128), (64, 128), (128, 256)]
)
def test_padded_pos_len_is_stick_aligned(seq_len: int, expected: int) -> None:
    assert hf_parakeet._padded_pos_len(seq_len) == expected
    assert hf_parakeet._padded_pos_len(seq_len) >= 2 * seq_len - 1


@pytest.mark.parametrize("seq_len", [5, 64, 128])
def test_rel_shift_table_matches_hf_rel_shift(seq_len: int) -> None:
    """The one-hot einsum reproduces HF's pad + view ``_rel_shift(bd)[..., :T]``."""
    torch.manual_seed(0)
    bd = torch.randn(2, 3, seq_len, 2 * seq_len - 1)
    ref = ParakeetEncoderAttention._rel_shift(None, bd)[..., :seq_len]
    padded = F.pad(bd, (0, hf_parakeet._padded_pos_len(seq_len) - bd.shape[-1]))
    out = torch.einsum("bhip,ijp->bhij", padded, hf_parakeet._rel_shift_table(seq_len))
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1e-2, 1.0, 1e4])
def test_patched_layernorm_matches_stock(scale: float) -> None:
    """Pre-scaling by LN_PRESCALE (eps scaled to match) leaves LayerNorm's output unchanged."""
    torch.manual_seed(0)
    ln = nn.LayerNorm(HIDDEN)
    nn.init.normal_(ln.weight)
    nn.init.normal_(ln.bias)
    patched = copy.deepcopy(ln)
    hf_parakeet._patch_layernorm(patched)
    x = torch.randn(2, T, HIDDEN) * scale
    torch.testing.assert_close(patched(x), ln(x), rtol=1e-4, atol=1e-4)


def test_glu_rewrite_matches_f_glu() -> None:
    x = torch.randn(2, 2 * HIDDEN, T)
    c = x.shape[1] // 2
    torch.testing.assert_close(x[:, :c] * torch.sigmoid(x[:, c:]), F.glu(x, dim=1))


def test_patched_attention_matches_stock() -> None:
    """Relative-position attention: contiguous keys, padded positions, one-hot shift."""
    torch.manual_seed(0)
    cfg = _tiny_config()
    stock = ParakeetEncoderAttention(cfg, layer_idx=0).eval()
    nn.init.normal_(stock.bias_u, std=0.1)
    nn.init.normal_(stock.bias_v, std=0.1)
    patched = copy.deepcopy(stock)
    hf_parakeet._patch_attention(patched, _ShiftHolder(T))
    h = torch.randn(1, T, HIDDEN)
    pos, padded = _positions(cfg, h)
    with torch.no_grad():
        ref, _ = stock(h, position_embeddings=pos)
        out, _ = patched(h, padded)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_two_stage_block_matches_stock_block() -> None:
    """Stage A -> depthwise conv -> stage B equals one stock ``ParakeetEncoderBlock``."""
    torch.manual_seed(0)
    cfg = _tiny_config()
    stock = ParakeetEncoderBlock(cfg, layer_idx=0).eval()
    nn.init.normal_(stock.self_attn.bias_u, std=0.1)
    nn.init.normal_(stock.self_attn.bias_v, std=0.1)
    layer = copy.deepcopy(stock)
    for name in (
        "norm_feed_forward1",
        "norm_self_att",
        "norm_conv",
        "norm_feed_forward2",
        "norm_out",
    ):
        hf_parakeet._patch_layernorm(getattr(layer, name))
    hf_parakeet._patch_attention(layer.self_attn, _ShiftHolder(T))
    stage_a, stage_b = (
        getattr(s, "_torchdynamo_orig_callable", s)
        for s in hf_parakeet._make_compiled_stages(layer)
    )
    h = torch.randn(1, T, HIDDEN) * 10
    pos, padded = _positions(cfg, h)
    with torch.no_grad():
        ref = stock(h, position_embeddings=pos)
        h2, g = stage_a(h, padded)
        out = stage_b(h2, layer.conv.depthwise_conv(g))
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
