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

"""to_batch_outer_layout keeps each batch row of a Spyre tensor contiguous.

Run on a Spyre pod: pytest tests/spyre/test_batch_outer_layout_spyre.py
"""

import torch

from hf_adapters.hf_common import to_batch_outer_layout


def test_batch_moves_outermost_and_keeps_values():
    x = torch.randn(7, 576, 128, dtype=torch.float16)
    dev = x.to("spyre")
    # The default 3-D layout interleaves the 7 rows one stick apart.
    assert list(dev.device_tensor_layout().device_size) == [576, 2, 7, 64]

    out = to_batch_outer_layout(dev)

    assert list(out.device_tensor_layout().device_size) == [7, 2, 576, 64]
    assert out.shape == dev.shape
    assert torch.equal(out.cpu(), dev.cpu())


def test_already_batch_outer_is_kept_and_copy_still_copies():
    dev = to_batch_outer_layout(
        torch.randn(3, 64, 128, dtype=torch.float16).to("spyre")
    )

    assert to_batch_outer_layout(dev) is dev
    copied = to_batch_outer_layout(dev, copy=True)
    assert copied is not dev
    assert copied.device_tensor_layout() == dev.device_tensor_layout()
    assert torch.equal(copied.cpu(), dev.cpu())


def test_single_row_keeps_the_default_layout():
    dev = torch.randn(1, 576, 128, dtype=torch.float16).to("spyre")
    layout = dev.device_tensor_layout()

    assert to_batch_outer_layout(dev) is dev
    copied = to_batch_outer_layout(dev, copy=True)
    assert copied is not dev
    assert copied.device_tensor_layout() == layout
