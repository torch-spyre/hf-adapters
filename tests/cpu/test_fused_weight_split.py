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
"""Numerical checks for the fused-weight splits (issue #694).

The stick-layout failure itself only reproduces on Spyre. These tests check
that the host-side split yields the same results as the fused layers.
"""

import torch
from transformers.pytorch_utils import Conv1D

from hf_adapters.hf_common import split_fused_linear
from hf_adapters.hf_gpt2 import _conv1d_to_linear, _split_c_attn

HIDDEN = 128


def _random_conv1d(out_features, in_features):
    conv = Conv1D(out_features, in_features)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    return conv


def test_split_c_attn_matches_fused_conv1d():
    conv = _random_conv1d(3 * HIDDEN, HIDDEN)
    x = torch.randn(2, 5, HIDDEN)

    expected = conv(x).split(HIDDEN, dim=-1)

    for linear, want in zip(_split_c_attn(conv, HIDDEN), expected):
        torch.testing.assert_close(linear(x), want)
        assert linear.weight.device == conv.weight.device
        assert linear.bias.device == conv.weight.device


def test_conv1d_to_linear_matches_conv1d():
    conv = _random_conv1d(4 * HIDDEN, HIDDEN)
    x = torch.randn(2, 5, HIDDEN)

    torch.testing.assert_close(_conv1d_to_linear(conv)(x), conv(x))


def test_split_fused_linear_matches_halves():
    w = torch.randn(2 * HIDDEN, 4 * HIDDEN)

    first, second = split_fused_linear(w)

    torch.testing.assert_close(first.weight, w[:HIDDEN])
    torch.testing.assert_close(second.weight, w[HIDDEN:])

