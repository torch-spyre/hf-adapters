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


"""Granite FlowState: real-valued S5 convolution on Spyre."""

import importlib

import torch
import torch.nn.functional as F

from hf_adapters.hf_common import (
    BLOCK_SIZE,
    SpyreUnsupportedModelError,
    bind_method,
    weak_method,
)

_preserve_cpu_dtypes = True
SPYRE_DTYPE = torch.float16
# Bound the quadratic DFT tables. Longer contexts use the hybrid FFT path.
_MAX_RESIDENT_LENGTH = 2048


def _readout(layer, states, feedthrough):
    x = states @ layer._spyre_readout + feedthrough
    # Spyre lacks expm1. Use exp(-2t)-1 = -2*tanh(t)/(1+tanh(t))
    # to avoid cancellation near zero in the negative branch of SELU.
    u = torch.tanh(0.5 * F.relu(-x))
    negative = -2.0 * u / (1.0 + u)
    x = 1.0507009873554805 * (F.relu(x) + 1.6732632423543772 * negative)
    return layer.norm(x * torch.sigmoid(layer.out(x)))


def _make_compiled_block(layer):
    def project(x, weights):
        return torch.bmm(x, weights)

    def readout(states, feedthrough):
        return _readout(layer, states, feedthrough)

    return (
        torch.compile(project, dynamic=False, fullgraph=True),
        torch.compile(readout, dynamic=False, fullgraph=True),
    )


def _on_device(x, weight):
    # Pad the time axis after stock normalization and embedding.
    return F.pad(x, (0, 0, 0, -x.size(-2) % BLOCK_SIZE)).to(weight)


def _layer_forward(self, x, scale_factor, min_context=None):
    ssm = self.ssm
    project, readout = self._spyre_compiled
    weight = self.out.weight
    length = x.size(0)
    kernel, b = ssm.get_discretized(scale_factor, L=length)
    # Pack the real and imaginary projections into a single batched matmul.
    inputs = _on_device(x.transpose(0, 1).contiguous(), weight)
    weights = torch.cat([b.real, b.imag], dim=1).transpose(1, 2).contiguous()
    projected = project(inputs, weights.to(weight)).cpu().float()[:, :length]
    real, imag = projected.transpose(0, 1).chunk(2, dim=-1)
    states = ssm.apply_ssm_kern_ff(
        torch.complex(real, imag), kernel, min_context=min_context
    )
    # The stock last layer only returns the suffix needed for the horizon.
    skip = x[-states.size(0) :]
    packed = torch.cat([states.real, states.imag], dim=-1).flatten(0, 1)
    feedthrough = (skip * ssm.D).flatten(0, 1)
    y = readout(_on_device(packed, weight), _on_device(feedthrough, weight))
    return skip + y.cpu().float()[: packed.size(0)].reshape_as(skip)


def _resident_block(layer, x, mask, basis, params):
    """One causal S5 layer. Complex numbers stay in paired real tensors."""
    cos, sin, inv_cos, inv_sin = basis
    br, bi, kr, ki = params
    batch, steps, _ = x.shape
    states = br.shape[-1]
    xr = (x @ br).transpose(1, 2).contiguous().view(-1, steps)
    xi = (x @ bi).transpose(1, 2).contiguous().view(-1, steps)
    # DFT, pointwise multiplication by the kernel spectrum, then inverse DFT.
    # Keep the DFTs as 2-D matmuls, but expose the batch axis for the
    # pointwise product so every series uses the same kernel spectrum.
    r = (xr @ cos - xi @ sin).view(batch, states, -1)
    i = (xr @ sin + xi @ cos).view(batch, states, -1)
    yr = (kr * r - ki * i).flatten(0, 1)
    yi = (kr * i + ki * r).flatten(0, 1)
    real = (yr @ inv_cos + yi @ inv_sin).view(batch, states, steps)
    imag = (yi @ inv_cos - yr @ inv_sin).view(batch, states, steps)
    packed = torch.cat(
        [real.transpose(1, 2).contiguous(), imag.transpose(1, 2).contiguous()], dim=-1
    )
    return (x + _readout(layer, packed, x * layer._spyre_d)) * mask


def _build_plan(encoder, length, scale, weight):
    """Cache only input-independent tensors. One plan per encoder bounds HBM use."""
    steps = ((length + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    n = 2 * steps

    def device(t):
        return t.contiguous().to(weight.dtype).to(weight.device)

    # Zero-extend to twice the padded length to avoid circular wraparound.
    # The forward DFT omits zero inputs, the inverse omits the unused tail.
    theta = (
        (-2 * torch.pi / n)
        * torch.arange(steps, dtype=torch.float64)[:, None]
        * torch.arange(n)
    )
    # Split inverse normalization between both transforms for FP16 range.
    c, s = theta.cos() / n**0.5, theta.sin() / n**0.5
    basis = tuple(device(v) for v in (c, s, c.T, s.T))
    mask = device((torch.arange(steps) < length).view(1, steps, 1))
    params = []
    for layer in encoder.layers:
        # The forecast API has a single sampling rate for the whole batch.
        kernel, b = layer.ssm.get_discretized(
            torch.tensor([scale], dtype=torch.float32), L=length
        )
        spectrum = torch.fft.fft(kernel.flip(1).transpose(1, 2), n=n)
        # Give each state's impulse response unit energy and fold the gain
        # into its input projection before rounding to FP16. This preserves
        # the convolution while keeping small B coefficients in range.
        gain = kernel.norm(dim=1).unsqueeze(-1)
        b = b * gain
        spectrum = spectrum / gain
        params.append(
            tuple(
                device(v)
                for v in (b[0].real.T, b[0].imag.T, spectrum.real, spectrum.imag)
            )
        )
    return basis, mask, params


def _encoder_forward(self, encoder_inputs, scale_factor=1.0, min_context=None):
    length = encoder_inputs.size(0)
    if length > _MAX_RESIDENT_LENGTH or (
        isinstance(scale_factor, torch.Tensor) and scale_factor.ndim > 0
    ):
        return self._spyre_hybrid_forward(encoder_inputs, scale_factor, min_context)

    weight = self.layers[0].out.weight
    key = (length, float(scale_factor), weight.device, weight.dtype)
    cached_key, plan = self._spyre_plan
    if key != cached_key:
        plan = _build_plan(self, length, float(scale_factor), weight)
        self._spyre_plan = (key, plan)
    basis, mask, params = plan
    h = _on_device(encoder_inputs.transpose(0, 1).contiguous(), weight)
    outputs = []
    for layer, weights in zip(self.layers, params):
        h = self._spyre_block(layer, h, mask, basis, weights).clone()
        outputs.append(h)

    # Stock FlowState exposes all layer outputs even in prediction mode.
    # Copy them only after the last layer, never between S5 layers.
    hidden = [h.cpu().float().transpose(0, 1)[:length] for h in outputs]
    if min_context is None:
        min_context = self.config.min_context
    hidden[-1] = hidden[-1][min(min_context, length) - 1 :]
    return self._spyre_output_type(last_hidden_state=hidden[-1], hidden_states=hidden)


def prepare_for_spyre(model) -> None:
    if model.config.mlp_type != "gated" or model.config.out_gating:
        raise SpyreUnsupportedModelError("FlowState requires the single gated MLP")
    model._spyre_cpu_submodules = ["model.norm", "model.embed", "model.decoder"]
    encoder = model.model.encoder
    for index, layer in enumerate(encoder.layers):
        model._spyre_cpu_submodules.append(f"model.encoder.layers.{index}.ssm")
        ssm = layer.ssm
        layer.register_buffer("_spyre_d", ssm.D.detach().clone(), persistent=False)
        # Re(C @ state) = Re(C) @ Re(state) - Im(C) @ Im(state).
        layer.register_buffer(
            "_spyre_readout",
            torch.cat([ssm.C_tilde_r, -ssm.C_tilde_i], dim=1).T.contiguous(),
            persistent=False,
        )
        layer._spyre_compiled = _make_compiled_block(layer)
        bind_method(layer, "forward", _layer_forward)

    encoder._spyre_plan = (None, None)
    encoder._spyre_output_type = importlib.import_module(
        "tsfm_public.models.flowstate.modeling_flowstate"
    ).FlowStateEncoderOutput
    encoder._spyre_block = torch.compile(_resident_block, dynamic=False, fullgraph=True)
    encoder._spyre_hybrid_forward = weak_method(encoder, "forward")
    bind_method(encoder, "forward", _encoder_forward)
