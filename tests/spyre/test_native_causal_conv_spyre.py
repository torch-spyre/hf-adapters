"""Strict native Conv1d merge gates for #922; current backend parity is blocked."""

from collections.abc import Callable

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._causal_conv import causal_conv, prepare_conv_weight

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kernel", [3, 4])
@torch.no_grad()
def test_native_causal_convolution(
    dtype: torch.dtype, compiled: bool, kernel: int
) -> None:
    import torch_spyre  # noqa: F401

    torch.manual_seed(922)
    conv = nn.Conv1d(128, 128, kernel, groups=128, bias=True, dtype=dtype)
    inputs = torch.randn(2, 128, 67, dtype=dtype) / 8
    expected = F.conv1d(
        F.pad(inputs, (kernel - 1, 0)), conv.weight, conv.bias, groups=128
    )
    weights = prepare_conv_weight(conv).to("spyre")
    bias: torch.Tensor = conv.bias.to("spyre")
    device_inputs = inputs.transpose(1, 2).contiguous().to("spyre").transpose(1, 2)
    state = torch.zeros(2, 64, 128, dtype=dtype, device="spyre").transpose(1, 2)
    torch.testing.assert_close(device_inputs.cpu(), inputs, rtol=0.002, atol=0.001)
    torch.testing.assert_close(
        weights.cpu().permute(2, 0, 1), conv.weight, rtol=0.002, atol=0.001
    )

    def convolve(
        x: torch.Tensor, history: torch.Tensor, decode: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return causal_conv(x, history, weights, bias, decode=decode)

    execute: Callable[
        [torch.Tensor, torch.Tensor, bool], tuple[torch.Tensor, torch.Tensor]
    ] = (
        torch.compile(convolve, dynamic=False, fullgraph=True) if compiled else convolve
    )
    outputs: list[torch.Tensor] = []
    output, state = execute(device_inputs[..., :64], state, False)
    outputs.append(output.cpu())
    for index in range(64, 67):
        output, state = execute(device_inputs[..., index : index + 1], state, True)
        assert output.device.type == "spyre"
        assert state.device.type == "spyre"
        outputs.append(output.cpu())
    torch.testing.assert_close(torch.cat(outputs, -1), expected, rtol=0.04, atol=0.004)
    torch.testing.assert_close(state.cpu(), inputs[..., -64:], rtol=0.002, atol=0.001)
