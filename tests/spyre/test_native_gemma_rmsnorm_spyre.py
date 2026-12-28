"""Stock unit-offset Gemma 2/3 RMSNorm on Spyre."""

import pytest
import torch
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize(
    "norm_type,width", ((Gemma2RMSNorm, 2304), (Gemma3RMSNorm, 1152))
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("tokens", (1, 64), ids=("decode", "prefill"))
@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "compiled"))
@torch.inference_mode()
def test_stock_gemma_rmsnorm(
    norm_type: type[Gemma2RMSNorm] | type[Gemma3RMSNorm],
    width: int,
    dtype: torch.dtype,
    tokens: int,
    compiled: bool,
) -> None:
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn((1, tokens, width), generator=generator).to(dtype)
    norm = norm_type(width, eps=1e-6).to(dtype)
    norm.weight.copy_(torch.randn(width, generator=generator) * 0.125)
    expected = norm(inputs).float()

    norm.to(device="spyre", dtype=dtype)
    execute = torch.compile(norm, dynamic=False, fullgraph=True) if compiled else norm
    actual = execute(inputs.to("spyre"))

    assert actual.device.type == "spyre"
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.02, atol=0.004)
