import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._vision_ops import (
    densify_depthwise_conv,
    fuse_conv_batch_norm,
    upsample_nearest,
)


@pytest.mark.parametrize("scale", [2, 3])
def test_upsample_nearest_matches_interpolate(scale: int) -> None:
    image = torch.arange(2 * 3 * 5 * 7).reshape(2, 3, 5, 7).float()
    expected = F.interpolate(image, scale_factor=scale, mode="nearest")
    actual = upsample_nearest(image, scale)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bias", [False, True])
def test_densify_depthwise_conv_preserves_output(bias: bool) -> None:
    generator = torch.Generator().manual_seed(1048)
    image = torch.randn(1, 8, 12, 14, generator=generator, dtype=torch.float64)
    depthwise = nn.Conv2d(8, 8, 3, stride=2, padding=1, groups=8, bias=bias).double()
    dense = densify_depthwise_conv(depthwise)
    assert dense.groups == 1
    torch.testing.assert_close(dense(image), depthwise(image), rtol=1e-12, atol=1e-12)


def test_fuse_densified_depthwise_conv_preserves_eval_output() -> None:
    generator = torch.Generator().manual_seed(1048)
    image = torch.randn(1, 8, 12, 14, generator=generator)
    depthwise = nn.Conv2d(8, 8, 3, stride=2, padding=1, groups=8)
    norm = nn.BatchNorm2d(8)
    layers = nn.Sequential(depthwise, norm, nn.LeakyReLU(0.1)).eval()
    with torch.no_grad():
        norm.running_mean.uniform_(-1, 1, generator=generator)
        norm.running_var.uniform_(0.5, 2, generator=generator)
        expected = layers(image)
        layers[0] = densify_depthwise_conv(depthwise)
        fuse_conv_batch_norm(layers, "0", "1")
        actual = layers(image)

    assert isinstance(layers[1], nn.Identity)
    torch.testing.assert_close(actual, expected)
