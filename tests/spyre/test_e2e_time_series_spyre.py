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


"""Compare registered forecasters with their stock CPU prediction models."""

import platform
import sys

import pytest
import torch
from model_registry import TIME_SERIES_PATHS

from hf_adapters import AutoSpyreModelForTimeSeriesPrediction
from hf_adapters._adapter_registry import resolve_time_series_adapter


# Match the granite-tsfm marker in pyproject.toml's test group. Missing
# dependencies on supported runners must still fail the comparison.
@pytest.mark.skipif(
    sys.version_info >= (3, 14) or platform.machine() in {"ppc64le", "s390x"},
    reason="The test group excludes granite-tsfm on Power, Z and Python 3.14+",
)
@pytest.mark.model_harness("time_series")
@pytest.mark.parametrize("model_path", TIME_SERIES_PATHS)
@torch.no_grad()
def test_time_series_forecast(model_path):
    _, prediction_cls = resolve_time_series_adapter(model_path)
    t = torch.arange(512, dtype=torch.float32)
    # Two independent histories also exercise models restricted to one channel.
    history = torch.stack([torch.sin(t / 12), torch.cos(t / 7)]).unsqueeze(-1)
    history[0, 110:123, 0] = torch.nan
    reference = prediction_cls.from_pretrained(model_path).eval()
    # Short contexts exposed larger tail errors in the FlowState DFT.
    lengths = (512, 128) if reference.config.model_type == "flowstate" else (512,)
    references = [
        reference(past_values=history[:, :length], prediction_length=64)
        for length in lengths
    ]
    del reference

    model = AutoSpyreModelForTimeSeriesPrediction.from_pretrained(model_path)
    assert any(p.device.type == "spyre" for p in model.parameters())
    for length, expected in zip(lengths, references):
        actual = model(past_values=history[:, :length], prediction_length=64)
        if model.config.model_type == "flowstate":
            assert [h.shape for h in actual.hidden_states] == [
                h.shape for h in expected.hidden_states
            ]
            assert all(h.device.type == "cpu" for h in actual.hidden_states)
        _check_forecast(actual, expected)


def _check_forecast(actual, expected):
    assert actual.prediction_outputs.shape == (2, 64, 1)
    # On unit-amplitude signals bound both average and worst-case drift.
    # The tails of the forecast distribution can vary more than its mean.
    for name, atol in (("prediction_outputs", 0.02), ("quantile_outputs", 0.04)):
        forecast = getattr(actual, name)
        target = getattr(expected, name)
        assert forecast.isfinite().all()
        torch.testing.assert_close(forecast, target, atol=atol, rtol=0)
        assert (forecast - target).abs().mean() < 0.01
