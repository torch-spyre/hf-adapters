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

"""FP8 scale sharding under tensor parallelism (no processes).

When an FP8 checkpoint loads with ``tp_plan``, Transformers' dequantizing
converters need each rank's slice of the weight *and* of its scale tensor.
``spyre_tensor_parallel._fp8_scale_shard_slices`` picks that scale slice for
per-tensor, per-row and 128x128 block scales, and refuses splits that would cut
a scale block. Real multi-card loading is covered by
``tests/spyre/test_tp_fp8_spyre.py``.
"""

import sys

import pytest


def _tp():
    import hf_adapters.spyre_tensor_parallel  # noqa: F401

    return sys.modules["hf_adapters.spyre_tensor_parallel"]


# --- scale tensors fed through the Spyre shard operation (dequantize path) ---


@pytest.mark.parametrize(
    ("shape", "dim", "world", "rank", "expected"),
    [
        # per-tensor scale: replicated
        ((1,), 0, 2, 1, (slice(None),)),
        ((1, 1), 1, 4, 3, (slice(None), slice(None))),
        # per-row scale [out, 1]: rowwise keeps all rows, colwise is a weight-like shard
        ((512, 1), 1, 2, 1, (slice(None), slice(None))),
        # block grid [4, 2] of a 512x256 weight
        ((4, 2), 0, 2, 1, (slice(2, 4), slice(None))),
        ((4, 2), 1, 2, 0, (slice(None), slice(0, 1))),
        ((4, 2), 0, 4, 3, (slice(3, 4), slice(None))),
    ],
)
def test_scale_shard_slices(shape, dim, world, rank, expected):
    got = _tp()._fp8_scale_shard_slices(shape, (512, 256), dim, world, rank, "w")
    assert got == expected


def test_weights_and_weight_pieces_are_not_scales():
    f = _tp()._fp8_scale_shard_slices
    assert f((512, 256), (512, 256), 0, 2, 0, "w") is None  # the weight itself
    assert f((256, 256), (512, 256), 0, 2, 0, "w") is None  # a fused-gate piece
    # per-row scale on a colwise weight: shards like the weight (generic path)
    assert f((512, 1), (512, 256), 0, 2, 1, "w") is None


def test_block_scale_split_by_shard_is_rejected():
    # 384 rows over 4 ranks = 96-row shards: a 128-row scale block is split.
    with pytest.raises(ValueError, match="splits a 128-wide FP8 scale block"):
        _tp()._fp8_scale_shard_slices((3, 2), (384, 256), 0, 4, 1, "w")
