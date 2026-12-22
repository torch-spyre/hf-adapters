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

"""``SpyreFP8Linear``: an FP8-weight linear layer (no network, no model).

Checks, for every scale layout (tensor / channel / block), both FP8 formats and
the compute dtypes Spyre and CPU use:

- ``forward`` equals ``F.linear`` with an independently dequantized weight
  (explicit per-block loop, FP8 -> float32 -> * scale -> compute dtype — the
  order Transformers uses when it dequantizes on load);
- the weight stays 1 byte per element and survives ``model.to(dtype)``;
- ``quantize_fp8`` round-trips a dense weight within FP8 precision;
- bad shapes / dtypes are rejected.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_adapters.quantization import SpyreFP8Linear, quantize_fp8

FP8_FORMATS = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
COMPUTE_DTYPES = [torch.bfloat16, torch.float16, torch.float32]

# (out, in) shapes: block-aligned, and ragged (partial last blocks).
SHAPES = [(256, 384), (200, 300)]


def _reference_dequantize(q, scale, granularity, block_size, dtype):
    """Independent dequantization, written as loops over scale cells."""
    w = q.to(torch.float32)
    out = torch.empty_like(w)
    rows, cols = w.shape
    s = scale.to(torch.float32)
    if granularity == "tensor":
        out = w * s.reshape(())
    elif granularity == "channel":
        for r in range(rows):
            out[r] = w[r] * s.reshape(-1)[r]
    else:
        br, bc = block_size
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                sl = (slice(i * br, (i + 1) * br), slice(j * bc, (j + 1) * bc))
                out[sl] = w[sl] * s[i, j]
    return out.to(dtype)


def _random_fp8(shape, granularity, block_size, fp8_dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    dense = torch.randn(shape, generator=g) * 0.05
    q, scale = quantize_fp8(dense, granularity, block_size, fp8_dtype)
    return dense, q, scale


LAYOUTS = [
    ("tensor", None),
    ("channel", None),
    ("block", (128, 128)),
    ("block", (64, 32)),  # non-square blocks
]
LAYOUT_IDS = ["tensor", "channel", "block128", "block64x32"]


@pytest.mark.parametrize("dtype", COMPUTE_DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", list(FP8_FORMATS))
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("with_bias", [False, True], ids=["nobias", "bias"])
def test_forward_matches_dequantized_linear(
    granularity, block_size, shape, fmt, dtype, with_bias
):
    _, q, scale = _random_fp8(shape, granularity, block_size, FP8_FORMATS[fmt])
    bias = torch.randn(shape[0]) * 0.1 if with_bias else None
    layer = SpyreFP8Linear(
        q, scale, granularity=granularity, block_size=block_size, bias=bias
    )

    w_ref = _reference_dequantize(q, scale, granularity, block_size, dtype)
    assert torch.equal(layer.dequantize(dtype), w_ref)

    x = torch.randn(3, 5, shape[1]).to(dtype)
    expected = F.linear(x, w_ref, None if bias is None else bias.to(dtype))
    out = layer(x)
    assert out.dtype == dtype
    assert out.shape == (3, 5, shape[0])
    assert torch.equal(out, expected)


@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("fmt", list(FP8_FORMATS))
def test_quantize_round_trip_is_within_fp8_precision(granularity, block_size, fmt):
    dense, q, scale = _random_fp8((200, 300), granularity, block_size, FP8_FORMATS[fmt])
    layer = SpyreFP8Linear(q, scale, granularity=granularity, block_size=block_size)
    restored = layer.dequantize(torch.float32)

    # Relative step of the format: e4m3 has 3 mantissa bits, e5m2 has 2.
    mantissa_bits = 3 if fmt == "e4m3" else 2
    rel_step = 2.0**-mantissa_bits
    # Each element is off by at most half a step of its own magnitude, plus
    # the subnormal floor relative to its scale.
    full_scale = _reference_dequantize(
        torch.ones_like(q, dtype=torch.float32),
        scale,
        granularity,
        block_size,
        torch.float32,
    )
    bound = dense.abs() * rel_step / 2 + full_scale * 2.0**-9 + 1e-12
    assert ((restored - dense).abs() <= bound).all()
    cos = F.cosine_similarity(restored.flatten(), dense.flatten(), dim=0)
    assert cos >= (0.999 if fmt == "e4m3" else 0.995)


def test_finer_scales_are_more_accurate():
    torch.manual_seed(0)
    dense = torch.randn(256, 256) * 0.05
    dense[:, :8] *= 50  # outlier columns hurt coarse scales most
    errors = {}
    for granularity, block_size in [
        ("tensor", None),
        ("channel", None),
        ("block", (128, 128)),
    ]:
        q, scale = quantize_fp8(dense, granularity, block_size)
        layer = SpyreFP8Linear(q, scale, granularity=granularity, block_size=block_size)
        errors[granularity] = (
            (layer.dequantize(torch.float32) - dense).abs().mean().item()
        )
    assert errors["block"] <= errors["tensor"]
    assert errors["channel"] <= errors["tensor"]


@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_from_linear_matches_quantize_fp8(granularity, block_size):
    torch.manual_seed(0)
    linear = nn.Linear(300, 200)
    layer = SpyreFP8Linear.from_linear(linear, granularity, block_size)
    q, scale = quantize_fp8(linear.weight, granularity, block_size)
    assert torch.equal(layer.fp8_weight().view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(layer.weight_scale, scale)
    assert torch.equal(layer.bias, linear.bias)
    assert layer.bias.requires_grad is False


def test_weight_is_one_byte_per_element():
    _, q, scale = _random_fp8((256, 384), "channel", None, torch.float8_e4m3fn)
    layer = SpyreFP8Linear(q, scale, granularity="channel")
    assert layer.qweight.dtype == torch.uint8
    assert layer.qweight.numel() * layer.qweight.element_size() == 256 * 384
    assert layer.fp8_weight().dtype == torch.float8_e4m3fn
    # The FP8 view shares storage with the stored bits: no hidden copy.
    assert layer.fp8_weight().data_ptr() == layer.qweight.data_ptr()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_module_cast_keeps_fp8_weight_and_float32_scale(dtype):
    _, q, scale = _random_fp8((200, 300), "block", (128, 128), torch.float8_e4m3fn)
    layer = SpyreFP8Linear(
        q, scale, granularity="block", block_size=(128, 128), bias=torch.randn(200)
    )
    before = layer.dequantize(dtype)

    model = nn.Sequential(layer).to(dtype)
    cast = model[0]
    assert cast.qweight.dtype == torch.uint8
    assert cast.weight_scale.dtype == torch.float32
    assert cast.bias.dtype == dtype
    assert torch.equal(cast.dequantize(dtype), before)

    x = torch.randn(2, 300, dtype=dtype)
    assert torch.equal(cast(x), F.linear(x, before, cast.bias))


def test_state_dict_round_trip():
    _, q, scale = _random_fp8((200, 300), "channel", None, torch.float8_e5m2)
    layer = SpyreFP8Linear(q, scale, granularity="channel", bias=torch.randn(200))
    state = layer.state_dict()
    assert set(state) == {"qweight", "weight_scale", "bias"}

    other = SpyreFP8Linear(
        torch.zeros_like(q),
        torch.ones_like(scale),
        granularity="channel",
        bias=torch.zeros(200),
    )
    other.load_state_dict(state)
    assert torch.equal(other.dequantize(), layer.dequantize())


@pytest.mark.parametrize(
    ("scale_shape", "granularity", "block_size"),
    [
        ((), "tensor", None),
        ((1,), "tensor", None),
        ((200,), "channel", None),
        ((200, 1), "channel", None),
    ],
)
def test_equivalent_scale_shapes_are_accepted(scale_shape, granularity, block_size):
    q = torch.zeros(200, 300).to(torch.float8_e4m3fn)
    layer = SpyreFP8Linear(
        q, torch.ones(scale_shape), granularity=granularity, block_size=block_size
    )
    assert layer.weight_scale.dim() == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weight": torch.zeros(4, 4)}, "FP8 tensor"),
        ({"weight": torch.zeros(4).to(torch.float8_e4m3fn)}, "2-D"),
        ({"granularity": "group"}, "unknown granularity"),
        ({"granularity": "block", "block_size": None}, "needs block_size"),
        (
            {"granularity": "channel", "weight_scale": torch.ones(3, 1)},
            "must have shape",
        ),
        (
            {
                "granularity": "block",
                "block_size": (128, 128),
                "weight_scale": torch.ones(1, 2),
            },
            "must have shape",
        ),
        ({"bias": torch.zeros(5)}, "bias must have shape"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, match):
    args = {
        "weight": torch.zeros(200, 300).to(torch.float8_e4m3fn),
        "weight_scale": torch.ones(1, 1),
        "granularity": "tensor",
        "block_size": None,
        "bias": None,
        **kwargs,
    }
    weight = args.pop("weight")
    scale = args.pop("weight_scale")
    with pytest.raises(ValueError, match=match):
        SpyreFP8Linear(weight, scale, **args)


def test_repr_describes_layout():
    q = torch.zeros(200, 300).to(torch.float8_e4m3fn)
    layer = SpyreFP8Linear(
        q, torch.ones(2, 3), granularity="block", block_size=(128, 128)
    )
    text = repr(layer)
    assert "fp8=e4m3" in text and "granularity=block" in text and "(128, 128)" in text


def test_has_no_weight_attribute():
    """Code written for nn.Linear must fail loudly, not edit raw FP8 bytes."""
    q = torch.zeros(200, 300).to(torch.float8_e4m3fn)
    layer = SpyreFP8Linear(q, torch.ones(1, 1), granularity="tensor")
    with pytest.raises(AttributeError):
        layer.weight  # noqa: B018
