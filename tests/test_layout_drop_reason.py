"""``_layout_drop_reason`` decides which recorded device layouts reach the YAML.

The test framework rebuilds each YAML tensor as a standalone tensor of the recorded
shape and applies ``device_size``/``stride_map`` to it. Layouts that only describe
the real run (views of a bigger buffer, tiled layouts that split a non-last dim)
must therefore be dropped. Every case below is a real layout from the Gemma-4-26B
model-ops YAML. This runs on CPU, without ``torch_spyre``:

    pytest --noconftest tests/test_layout_drop_reason.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_TORCHOP_YAML = (
    Path(__file__).resolve().parents[1]
    / "utils"
    / "model_ops"
    / "utils"
    / "torchop_yaml.py"
)


@pytest.fixture(scope="module")
def drop_reason():
    spec = importlib.util.spec_from_file_location("_torchop_yaml_layout", _TORCHOP_YAML)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._layout_drop_reason


def _contiguous_stride(shape):
    stride, acc = [], 1
    for s in reversed(shape):
        stride.append(acc)
        acc *= s
    return stride[::-1]


# (shape, device_size): layouts that replay correctly and must be kept.
KEPT = [
    # embedding weight: last dim split into 64-element sticks
    ([262144, 2816], [262144, 44, 64]),
    # 2-D weight, dims permuted on the device
    ([2816, 8192], [128, 2816, 64]),
    ([512, 2816], [44, 512, 64]),
    # 3-D KV-cache tensors: last dim split into sticks (+1 device dim)
    ([513, 16, 256], [513, 16, 4, 64]),
    ([512, 704, 704], [512, 704, 11, 64]),
    ([13, 512, 128], [512, 2, 13, 64]),
    # 1-D tensor
    ([512], [16, 32]),
    # broadcast / size-1 dims: stride of a size-1 dim is arbitrary, so the
    # contiguity check must skip it
    ([1, 2880, 1152], [2880, 18, 1, 64]),
    ([64, 8, 1, 1, 1], [8, 1, 1, 1, 64, 64]),
    ([1, 1, 1], [1, 1, 1, 32]),
]


@pytest.mark.parametrize("shape, device_size", KEPT)
def test_valid_layouts_are_kept(drop_reason, shape, device_size):
    assert drop_reason(shape, _contiguous_stride(shape), 0, device_size) is None


def test_size_one_dim_with_odd_stride_is_still_contiguous(drop_reason):
    # expand()/unsqueeze() leave arbitrary strides on size-1 dims.
    shape = [1, 2880, 1152]
    assert drop_reason(shape, [99999, 1152, 1], 0, [2880, 18, 1, 64]) is None


def test_view_with_storage_offset_is_dropped(drop_reason):
    # torch.mul input in the Gemma run: a [1, N, 1, 128] slice of a larger cache.
    # Its device_size [22, 2880, 64] describes the whole base buffer.
    reason = drop_reason(
        [1, 2880, 1, 128], [4055040, 1408, 128, 1], 1152, [22, 2880, 64]
    )
    assert reason is not None
    assert reason.startswith("view")
    assert "storage_offset=1152" in reason


def test_non_contiguous_without_offset_is_dropped(drop_reason):
    # transposed 2-D tensor
    reason = drop_reason([8, 64], [1, 8], 0, [8, 8, 64])
    assert reason is not None
    assert reason.startswith("view")


def test_contiguous_with_storage_offset_is_dropped(drop_reason):
    reason = drop_reason([8, 64], [64, 1], 64, [8, 64, 1])
    assert reason is not None
    assert reason.startswith("view")


# (shape, device_size): tiled layouts that split a non-last dim (index_copy_ tables).
SPLIT_NON_LAST = [
    ([1428480, 256], [11160, 128, 4, 64]),
    ([357120, 512], [2790, 128, 8, 64]),
]


@pytest.mark.parametrize("shape, device_size", SPLIT_NON_LAST)
def test_split_non_last_dim_is_dropped(drop_reason, shape, device_size):
    reason = drop_reason(shape, _contiguous_stride(shape), 0, device_size)
    assert reason is not None
    assert reason.startswith("split non-last dim")


def test_rank_threshold_is_exactly_two_extra_dims(drop_reason):
    shape = [100, 256]
    stride = _contiguous_stride(shape)
    assert drop_reason(shape, stride, 0, [100, 4, 64]) is None  # +1: kept
    assert drop_reason(shape, stride, 0, [10, 10, 4, 64]) is not None  # +2: dropped


def test_view_is_reported_before_split(drop_reason):
    # A tensor that is both a view and split reports the view (checked first).
    reason = drop_reason([8, 64], [1, 8], 0, [1, 2, 3, 4])
    assert reason.startswith("view")


def test_scalar_tensor_layout_is_kept(drop_reason):
    # A 0-d tensor's normal layout is device_size [1, 64] (rank 2). Seen on the
    # aten.mul.Tensor scalars in the Gemma YAML.
    assert drop_reason([], [], 0, [1, 64]) is None
