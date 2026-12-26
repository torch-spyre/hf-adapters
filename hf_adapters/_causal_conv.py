"""Causal history and state handling around native depthwise Conv1d.

The native kernel receives zero padding and dilation one. Channels remain on
the device stick by assembling history in NLC order and storing weights in
1KC order; temporal shift matrices are unnecessary.
"""

import torch
from torch import nn
from torch.nn import functional as F


def prepare_conv_weight(conv: nn.Conv1d) -> nn.Parameter:
    """Materialize a channels-last view before the model's device transfer."""
    return nn.Parameter(
        conv.weight.detach().permute(1, 2, 0).contiguous(), requires_grad=False
    )


def causal_conv(
    inputs: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    decode: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convolve NCL inputs with 1KC weights and carry the fixed-width state.

    Prefill retains the adapter's left-zero-padding convention for a short
    chunk. Decode appends one live token, optionally followed by stick padding,
    to the previous history. The returned output has exactly the input length
    in either mode.
    """
    length = inputs.shape[-1]
    state_length = state.shape[-1]
    if not decode and length < state_length:
        inputs = F.pad(inputs, (state_length - length, 0))
    history = torch.cat((state.transpose(1, 2), inputs.transpose(1, 2)), dim=1)
    history_ncl = history.transpose(1, 2)
    output = F.conv1d(
        history_ncl, weight.permute(2, 0, 1), bias, groups=inputs.shape[1]
    )
    # Decode carries one live token at column zero; any further columns are
    # stick padding and must not enter the history.
    next_state = (
        history[:, 1 : state_length + 1, :].transpose(1, 2)
        if decode
        else inputs[..., -state_length:]
    )
    return output[..., -length:], next_state
