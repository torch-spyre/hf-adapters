"""Merge gate for retiring the shared vision LayerNorm workaround (#923).

These assertions intentionally remain strict while the native backend produces
NaNs on constant and near-constant rows. Do not mark the removal ready until
they pass on the required backend and prepared tower parity is established.
"""

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("width", [128, 768, 1152])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_native_layernorm_stability(
    width: int, dtype: torch.dtype, compiled: bool
) -> None:
    import torch_spyre  # noqa: F401

    torch.manual_seed(923)
    inputs = torch.stack(
        (
            torch.ones(width),
            1 + torch.linspace(-0.01, 0.01, width),
            torch.full((width,), 10000.0),
            torch.randn(width),
        )
    ).to(dtype)[None]
    weight = torch.linspace(0.75, 1.25, width).to(dtype)
    bias = torch.linspace(-0.1, 0.1, width).to(dtype)
    expected = F.layer_norm(inputs, (width,), weight, bias, eps=1e-5)

    def normalize(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (width,), w, b, eps=1e-5)

    execute: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = (
        torch.compile(normalize, dynamic=False, fullgraph=True)
        if compiled
        else normalize
    )
    actual = execute(inputs.to("spyre"), weight.to("spyre"), bias.to("spyre"))
    assert actual.device.type == "spyre"
    values = actual.cpu()
    assert torch.isfinite(values).all()
    torch.testing.assert_close(values, expected, rtol=0.04, atol=0.04)
