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

"""Stock tanh GELU and its floating-point cube exponent on native Spyre."""

import math

import pytest
import torch
import torch_spyre  # noqa: F401
from transformers.activations import ACT2FN

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


def _cube(inputs: torch.Tensor) -> torch.Tensor:
    return torch.pow(inputs, 3.0)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("shape", ((1, 128), (2, 64, 128)))
@pytest.mark.parametrize("compiled", (False, True))
def test_native_cube_accepts_the_hf_float_exponent(
    dtype: torch.dtype, shape: tuple[int, ...], compiled: bool
) -> None:
    values = torch.tensor([-2, -1, 0, 1, 2], dtype=dtype)
    count = math.prod(shape)
    inputs = values.repeat((count + 4) // 5)[:count].reshape(shape)
    expected = _cube(inputs)
    cube = torch.compile(_cube, dynamic=False, fullgraph=True) if compiled else _cube

    actual = cube(inputs.to("spyre"))

    assert actual.device.type == "spyre"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "activation_name", ("gelu_new", "gelu_fast", "gelu_pytorch_tanh")
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("shape", ((1, 128), (2, 64, 128)))
@pytest.mark.parametrize("compiled", (False, True))
def test_stock_tanh_gelu_runs_without_an_adapter_patch(
    activation_name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    compiled: bool,
) -> None:
    activation: torch.nn.Module = ACT2FN[activation_name]
    values = torch.arange(-8, 9, dtype=dtype) / 4
    count = math.prod(shape)
    inputs = values.repeat((count + 16) // 17)[:count].reshape(shape)
    expected = activation(inputs)
    execute = (
        torch.compile(activation, dynamic=False, fullgraph=True)
        if compiled
        else activation
    )

    actual = execute(inputs.to("spyre"))

    assert actual.device.type == "spyre"
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), rtol=0.02, atol=0.004
    )
