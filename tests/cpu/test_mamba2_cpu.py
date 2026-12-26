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

"""The Spyre-form Mamba2 mixer (``_mamba2``) against stock HF ``NemotronHMamba2Mixer``.

A prefill that is not a whole number of chunks, then single-token decode steps on
the carried states, must match the stock mixer run over the whole sequence.
"""

import pytest
import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer

from hf_adapters import _mamba2

DECODE_STEPS = 3


def _mixer(head_dim: int, a_scale: float) -> NemotronHMamba2Mixer:
    config = NemotronHConfig(
        hidden_size=96,
        mamba_num_heads=4,
        mamba_head_dim=head_dim,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        layer_norm_epsilon=1e-5,
        time_step_min=1e-3,
        use_conv_bias=True,
        use_bias=False,
        layers_block_type=["mamba"],
        num_hidden_layers=1,
    )
    mixer = NemotronHMamba2Mixer(config, layer_idx=0).float().eval()
    with torch.no_grad():
        mixer.A_log.copy_(torch.log(a_scale * (0.5 + torch.rand(4))))
        mixer.dt_bias.normal_()
        mixer.D.normal_()
        mixer.norm.weight.add_(0.1 * torch.randn(mixer.norm.weight.shape))
    return mixer


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.double().flatten(), b.double().flatten(), dim=0
    ).item()


@pytest.mark.parametrize("head_dim", [64, 80])
@pytest.mark.parametrize("length", [32, 40])
@torch.no_grad()
def test_prefill_then_decode_matches_hf(head_dim: int, length: int) -> None:
    torch.manual_seed(7)
    mixer = _mixer(head_dim, a_scale=1.0)
    shape = _mamba2.Mamba2Shape.from_config(mixer.config)
    h = torch.randn(1, length + DECODE_STEPS, 96)
    expected = mixer(h)  # stock mixer over the whole sequence

    w = _mamba2.prepare_weights(mixer, shape)
    c = _mamba2.prefill_inputs(length, shape)
    padded = torch.cat(
        [h[:, :length], torch.zeros(1, c["valid"].shape[0] - length, 96)], dim=1
    )
    out, conv_state, ssm_state = _mamba2.prefill(w, padded, c, shape)
    torch.testing.assert_close(
        out[:, :length], expected[:, :length], atol=1e-4, rtol=1e-4
    )
    for t in range(length, length + DECODE_STEPS):
        out, conv_state, ssm_state = _mamba2.decode(
            w, h[:, t : t + 1], conv_state, ssm_state, shape
        )
        torch.testing.assert_close(out, expected[:, t : t + 1], atol=1e-4, rtol=1e-4)


def _cumsum_fp16_accumulator(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """cumsum with an fp16 running sum: rounded after every add, as an fp16 device reduction can be."""
    out, acc = [], torch.zeros_like(x.select(dim, 0)).half()
    for i in range(x.shape[dim]):
        acc = (acc + x.select(dim, i).half()).half()
        out.append(acc)
    return torch.stack(out, dim).to(x.dtype)


@torch.no_grad()
def test_exponents_survive_an_fp16_accumulating_cumsum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """|A*dt| of ~400 per token (as in real Nemotron-H heads): the stock form's exp(sum - cumsum)
    explodes when cumsum accumulates in fp16; the module's exponents do not subtract prefix sums.
    """
    torch.manual_seed(7)
    a = -(torch.rand(4, 16) * 400)
    stock = torch.exp(a.sum(-1, keepdim=True) - _cumsum_fp16_accumulator(a))
    assert stock.max() > 1.5, "control: the prefix-sum difference must go positive"

    mixer = _mixer(64, a_scale=400.0)
    shape = _mamba2.Mamba2Shape.from_config(mixer.config)
    h = torch.randn(1, 48, 96)
    expected = mixer(h)
    w = _mamba2.prepare_weights(mixer, shape)
    c = _mamba2.prefill_inputs(48, shape)
    w64 = {k: v.double() for k, v in w.items()}
    _, _, state64 = _mamba2.prefill(
        w64, h.double(), {k: v.double() for k, v in c.items()}, shape
    )
    monkeypatch.setattr(_mamba2.torch, "cumsum", _cumsum_fp16_accumulator)
    out, _, ssm_state = _mamba2.prefill(w, h, c, shape)
    assert torch.isfinite(out).all() and torch.isfinite(ssm_state).all()
    assert _cos(out, expected) > 0.9999
    assert (
        _cos(ssm_state, state64) > 0.9999
    )  # the state is where the stock form blew up


def test_heads_must_split_into_groups() -> None:
    config = NemotronHConfig(
        mamba_num_heads=6, n_groups=4, layers_block_type=["mamba"], num_hidden_layers=1
    )
    with pytest.raises(ValueError, match="not a multiple of n_groups"):
        _mamba2.Mamba2Shape.from_config(config)
