import torch
from torch import Tensor, nn


def upsample_nearest(image: Tensor, scale: int) -> Tensor:
    """Integer nearest resize without a gather, keeping channels on the innermost stick."""
    batch, channels, height, width = image.shape
    pixels = image.permute(0, 2, 3, 1)[:, :, None, :, None, :]
    pixels = pixels.expand(batch, height, scale, width, scale, channels).reshape(
        batch, height * scale, width * scale, channels
    )
    return pixels.permute(0, 3, 1, 2).contiguous()


def densify_depthwise_conv(conv: nn.Conv2d) -> nn.Conv2d:
    """Replace a multiplier-one depthwise conv with an equivalent dense conv on CPU."""
    if not conv.groups == conv.in_channels == conv.out_channels:
        raise ValueError("Expected a multiplier-one depthwise convolution")
    pad = conv.padding
    dense = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        (conv.kernel_size[0], conv.kernel_size[1]),
        (conv.stride[0], conv.stride[1]),
        pad if isinstance(pad, str) else (pad[0], pad[1]),
        (conv.dilation[0], conv.dilation[1]),
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        dense.weight.zero_()
        channels = torch.arange(conv.out_channels, device=conv.weight.device)
        dense.weight[channels, channels] = conv.weight[:, 0]
        if dense.bias is not None and conv.bias is not None:
            dense.bias.copy_(conv.bias)
    return dense
