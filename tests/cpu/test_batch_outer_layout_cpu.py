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

"""CPU tests for to_batch_outer_layout.

Off Spyre there is no device layout, so the helper only honours ``copy``.
"""

import torch

from hf_adapters.hf_common import to_batch_outer_layout


def test_cpu_tensor_is_returned_as_is():
    x = torch.randn(7, 64, 128, dtype=torch.float16)
    assert to_batch_outer_layout(x) is x


def test_copy_returns_a_fresh_equal_tensor():
    x = torch.randn(7, 64, 128, dtype=torch.float16)
    out = to_batch_outer_layout(x, copy=True)
    assert out is not x
    assert out.data_ptr() != x.data_ptr()
    assert torch.equal(out, x)
