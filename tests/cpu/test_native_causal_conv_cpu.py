"""Chunked native convolution versus a full-sequence independent CPU oracle."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._causal_conv import causal_conv, prepare_conv_weight
from hf_adapters.hf_lfm2 import _causal_depthwise_conv
from hf_adapters.hf_qwen3_5 import _causal_conv_decode, _causal_conv_prefill


@pytest.mark.parametrize("family", ["lfm2", "qwen3_5"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("prefill_length", [32, 64, 128])
@torch.no_grad()
def test_chunked_convolution(family: str, batch: int, prefill_length: int) -> None:
    torch.manual_seed(922)
    kernel = 3 if family == "lfm2" else 4
    conv = nn.Conv1d(128, 128, kernel, groups=128, bias=family == "lfm2")
    inputs = torch.randn(batch, 128, prefill_length + 3)
    expected = F.conv1d(
        F.pad(inputs, (kernel - 1, 0)), conv.weight, conv.bias, groups=128
    )
    if family == "qwen3_5":
        expected = F.silu(expected)
    weight = prepare_conv_weight(conv)
    state = torch.zeros(batch, 128, 64)
    outputs: list[torch.Tensor] = []
    if family == "lfm2":
        output, state = _causal_depthwise_conv(
            inputs[..., :prefill_length], state, weight, conv.bias, decode=False
        )
        outputs.append(output)
    else:
        for start in range(0, prefill_length, 64):
            output, state = _causal_conv_prefill(
                inputs[..., start : min(start + 64, prefill_length)], state, weight
            )
            outputs.append(output)
    for start in range(prefill_length, prefill_length + 3):
        token = inputs[..., start : start + 1]
        if family == "lfm2":
            output, state = _causal_depthwise_conv(
                token, state, weight, conv.bias, decode=True
            )
        else:
            output, state = _causal_conv_decode(token, state, weight)
        outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs, -1), expected)
    expected_state = F.pad(inputs, (max(0, 64 - inputs.shape[-1]), 0))[..., -64:]
    torch.testing.assert_close(state, expected_state)


@torch.no_grad()
def test_nonzero_prefill_history() -> None:
    torch.manual_seed(923)
    conv = nn.Conv1d(128, 128, 4, groups=128)
    state = torch.randn(2, 128, 64)
    inputs = torch.randn(2, 128, 64)
    reference = F.conv1d(
        torch.cat((state[..., -3:], inputs), -1), conv.weight, conv.bias, groups=128
    )
    output, next_state = causal_conv(
        inputs, state, prepare_conv_weight(conv), conv.bias, decode=False
    )
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(next_state, inputs)


@torch.no_grad()
def test_stick_padded_decode_keeps_history() -> None:
    """LFM2 decode pads its live token to a full stick before convolving."""
    torch.manual_seed(924)
    conv = nn.Conv1d(128, 128, 3, groups=128)
    state = torch.randn(2, 128, 64)
    token = torch.randn(2, 128, 1)
    padded_token = F.pad(token, (0, 63))
    reference = F.conv1d(
        torch.cat((state[..., -2:], token), -1), conv.weight, conv.bias, groups=128
    )
    output, next_state = causal_conv(
        padded_token, state, prepare_conv_weight(conv), conv.bias, decode=True
    )
    assert output.shape[-1] == 64
    torch.testing.assert_close(output[..., :1], reference)
    torch.testing.assert_close(next_state, torch.cat((state[..., 1:], token), -1))
