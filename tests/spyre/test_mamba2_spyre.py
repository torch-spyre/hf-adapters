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

"""The Spyre-form Mamba2 mixer (``_mamba2``) compiled on Spyre in fp16 vs stock HF in fp32.

Nemotron-Nano-9B-v2 mixer dims (head_dim 80, padded to 128) with large-|A| heads, the
case where the stock prefix-difference exponents went to NaN on the card.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_mamba2_spyre.py
"""

import pytest
import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

from hf_adapters import _mamba2

DECODE_STEPS = 4
COS_MIN = 0.999


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.double().flatten(), b.double().flatten(), dim=0
    ).item()


@pytest.fixture(scope="module")
def mixer() -> NemotronHMamba2Mixer:
    torch.manual_seed(11)
    config = NemotronHConfig(
        hidden_size=4480,
        mamba_num_heads=128,
        mamba_head_dim=80,
        ssm_state_size=128,
        n_groups=8,
        conv_kernel=4,
        chunk_size=128,
        layer_norm_epsilon=1e-5,
        time_step_min=1e-3,
        use_conv_bias=True,
        use_bias=False,
        layers_block_type=["mamba"],
        num_hidden_layers=1,
    )
    m = NemotronHMamba2Mixer(config, layer_idx=0).float().eval()
    with torch.no_grad():
        m.A_log.copy_(torch.log(torch.logspace(-1, 2.6, 128)))  # |A| from 0.1 to ~400
        m.dt_bias.uniform_(-4, 1)
        m.in_proj.weight.mul_(0.5)
    return m


@pytest.mark.parametrize("length", [128, 300, 512])
@torch.no_grad()
def test_mamba2_prefill_and_decode_spyre(
    mixer: NemotronHMamba2Mixer, length: int
) -> None:
    shape = _mamba2.Mamba2Shape.from_config(mixer.config)
    h = 0.5 * torch.randn(1, length + DECODE_STEPS, shape.hidden)
    expected = mixer(h)  # HF reference first

    dev = lambda t: t.to(torch.float16).to("spyre")  # noqa: E731
    w = {k: dev(v) for k, v in _mamba2.prepare_weights(mixer, shape).items()}
    consts = _mamba2.prefill_inputs(length, shape)
    c = {k: dev(v) for k, v in consts.items()}
    padded = torch.cat(
        [
            h[:, :length],
            torch.zeros(1, consts["valid"].shape[0] - length, shape.hidden),
        ],
        dim=1,
    )
    prefill = torch.compile(
        lambda x, cs: _mamba2.prefill(w, x, cs, shape), dynamic=False
    )
    decode = torch.compile(
        lambda x, cs, ss: _mamba2.decode(w, x, cs, ss, shape), dynamic=False
    )

    out, conv_state, ssm_state = prefill(dev(padded), c)
    out = out.cpu().float()[:, :length]
    assert torch.isfinite(out).all()
    assert _cos(out, expected[:, :length]) >= COS_MIN
    for t in range(length, length + DECODE_STEPS):
        out, conv_state, ssm_state = decode(dev(h[:, t : t + 1]), conv_state, ssm_state)
        got = out.cpu().float()
        assert torch.isfinite(got).all()
        assert _cos(got, expected[:, t : t + 1]) >= COS_MIN, f"decode step {t - length}"
