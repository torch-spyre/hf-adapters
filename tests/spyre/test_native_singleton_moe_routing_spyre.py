"""Exercise the GPT-OSS and OLMoE expert decode paths with a single routed row."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hf_adapters import hf_gpt_oss, hf_olmoe
from hf_adapters.hf_common import prepare_moe_expert_weights

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@torch.no_grad()
def test_gpt_oss_singleton_decode(dtype: torch.dtype) -> None:
    torch.manual_seed(741)
    experts, hidden, intermediate = 32, 128, 128
    x = torch.randn(1, hidden, dtype=dtype) * 0.25
    scores = torch.randperm(experts).reshape(1, -1).to(dtype) / 16
    fused: torch.Tensor = (
        torch.randn(experts, hidden, 2 * intermediate, dtype=dtype) * 0.05
    )
    down: torch.Tensor = torch.randn(experts, intermediate, hidden, dtype=dtype) * 0.05
    bias = torch.randn(experts, 2 * intermediate, dtype=dtype) * 0.01
    down_bias = torch.randn(experts, hidden, dtype=dtype) * 0.01
    cpu = SimpleNamespace(
        gate_proj=fused[..., ::2].contiguous(),
        up_proj=fused[..., 1::2].contiguous(),
        gate_bias=bias[:, None, ::2].contiguous(),
        up_bias=bias[:, None, 1::2].contiguous(),
        down_proj=down,
        down_bias=down_bias[:, None],
        alpha=1.702,
        limit=7.0,
    )
    device = SimpleNamespace(
        gate_up_proj=fused,
        gate_up_proj_bias=bias,
        down_proj=down,
        down_proj_bias=down_bias,
        alpha=cpu.alpha,
        limit=cpu.limit,
    )
    expected = hf_gpt_oss._moe_decode_token(x, scores, cpu, 4, 64)
    hf_gpt_oss._prepare_experts(device)
    decode = torch.compile(hf_gpt_oss._moe_decode_token, fullgraph=True, dynamic=False)
    actual = decode(x.to("spyre"), scores.to("spyre"), device, 4, 64)
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), atol=0.005, rtol=0.025
    )
    assert F.cosine_similarity(actual.cpu().float(), expected.float()).item() > 0.99


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@torch.no_grad()
def test_olmoe_singleton_decode(dtype: torch.dtype) -> None:
    torch.manual_seed(742)
    experts, hidden, intermediate = 64, 128, 128
    x = torch.randn(1, hidden, dtype=dtype) * 0.25
    x[0, 0] = 1
    router = torch.zeros(experts, hidden, dtype=dtype)
    router[:, 0] = torch.randperm(experts).to(dtype) / 32
    fused: torch.Tensor = (
        torch.randn(experts, 2 * intermediate, hidden, dtype=dtype) * 0.05
    )
    down: torch.Tensor = torch.randn(experts, hidden, intermediate, dtype=dtype) * 0.05
    expected = hf_olmoe._moe_decode(
        x,
        router,
        fused[:, :intermediate].transpose(1, 2).contiguous(),
        fused[:, intermediate:].transpose(1, 2).contiguous(),
        down.transpose(1, 2).contiguous(),
        8,
        False,
        32,
        64,
    )
    device = SimpleNamespace(gate_up_proj=fused, down_proj=down)
    prepare_moe_expert_weights(device)
    decode = torch.compile(hf_olmoe._moe_decode, fullgraph=True, dynamic=False)
    actual = decode(
        x.to("spyre"),
        router.to("spyre"),
        device.decode_gate_proj,
        device.decode_up_proj,
        device.decode_down_proj,
        8,
        False,
        32,
        64,
    )
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), atol=0.005, rtol=0.025
    )
    assert F.cosine_similarity(actual.cpu().float(), expected.float()).item() > 0.99
