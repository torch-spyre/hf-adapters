"""Regression test: split_fused_linear on a transposed/sliced Spyre weight.

Cloning an offset slice of a transposed Spyre tensor used to fail in
torch_spyre's restickify pass with
"no mechanism to resolve stick incompatibility".

Spyre stores fp16 as SEN169_FP16, so a CPU -> Spyre -> CPU round trip is not
bit-exact against IEEE fp16 (differences of about 1 ulp). Spyre comparisons
therefore use a tolerance instead of torch.equal.
"""
import pytest
import torch

pytest.importorskip("torch_spyre")

from hf_adapters.hf_common import split_fused_linear  # noqa: E402

RTOL = 1e-2
ATOL = 1e-3


def _expected(w_cpu):
    half = w_cpu.shape[0] // 2
    return w_cpu[:half], w_cpu[half:]


def test_split_cpu_weight():
    w = torch.randn(512, 256, dtype=torch.float16)
    gate, up = split_fused_linear(w)
    g_ref, u_ref = _expected(w)
    assert gate.weight.shape == g_ref.shape
    assert up.weight.shape == u_ref.shape
    assert torch.equal(gate.weight.detach(), g_ref)
    assert torch.equal(up.weight.detach(), u_ref)


def test_split_transposed_spyre_weight():
    base = torch.randn(2048, 8192, dtype=torch.float16)
    w_spyre = base.to("spyre").t()  # non-contiguous view, shape [8192, 2048]
    gate, up = split_fused_linear(w_spyre)

    g_ref, u_ref = _expected(base.t())
    assert gate.weight.device == w_spyre.device
    assert up.weight.device == w_spyre.device
    assert gate.weight.shape == g_ref.shape
    assert up.weight.shape == u_ref.shape

    torch.testing.assert_close(
        gate.weight.detach().cpu(), g_ref, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        up.weight.detach().cpu(), u_ref, rtol=RTOL, atol=ATOL
    )

