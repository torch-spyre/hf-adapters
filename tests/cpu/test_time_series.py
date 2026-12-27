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


"""Offline forecast parity with the optional IBM TSFM package."""

import pytest
import torch

from hf_adapters import hf_flowstate, hf_patchtst_fm
from hf_adapters.auto_spyre_model import AutoSpyreModelForTimeSeriesPrediction
from hf_adapters.hf_common import (
    SpyreNoAdapterError,
    SpyreUnsupportedModelError,
    move_model_to_spyre,
)


def test_reject_other_model_type(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "patchtst"}')
    with pytest.raises(SpyreNoAdapterError, match="patchtst"):
        AutoSpyreModelForTimeSeriesPrediction.from_pretrained(tmp_path)


@pytest.mark.parametrize("stride", [4, 16])
def test_patchtst_fm_rejects_overlap_add(stride):
    tsfm = pytest.importorskip("tsfm_public")
    config = tsfm.PatchTSTFMConfig(
        context_length=256,
        d_patch=8,
        patch_stride=stride,
        patch_loss_windowing="triangular",
        d_model=64,
        n_head=1,
        n_layer=1,
    )
    model = tsfm.PatchTSTFMForPrediction(config).eval()
    with pytest.raises(
        SpyreUnsupportedModelError, match=rf"patch_stride={stride}.*d_patch=8"
    ):
        hf_patchtst_fm.prepare_for_spyre(model)


@pytest.mark.parametrize("stride", [None, 8])
@torch.no_grad()
def test_patchtst_fm_forecast_parity(force_eager, stride):
    tsfm = pytest.importorskip("tsfm_public")
    torch.manual_seed(42)
    config = tsfm.PatchTSTFMConfig(
        context_length=512,
        d_patch=8,
        patch_stride=stride,
        d_model=128,
        n_head=2,
        n_layer=2,
        num_quantile=9,
    )
    model = tsfm.PatchTSTFMForPrediction(config).eval()
    history = torch.randn(2, 123, 2)
    history[0, 35:42, 1] = torch.nan
    padding = torch.zeros_like(history, dtype=torch.bool)
    padding[1, :36] = True
    kwargs = dict(
        past_values=history,
        pad_mask=padding,
        prediction_length=17,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    expected = model(**kwargs)
    # Isolate the effects of the extra patch padding from BF16 roundoff.
    move_model_to_spyre(model, hf_patchtst_fm, torch.float32)
    actual = model(**kwargs)
    assert actual.prediction_outputs.shape == (2, 17, 2)
    assert actual.quantile_outputs.shape == (2, 3, 17, 2)
    torch.testing.assert_close(actual.prediction_outputs, expected.prediction_outputs)
    torch.testing.assert_close(actual.quantile_outputs, expected.quantile_outputs)


@torch.no_grad()
def test_flowstate_forecast_parity(force_eager, monkeypatch):
    tsfm = pytest.importorskip("tsfm_public")
    torch.manual_seed(42)
    config = tsfm.FlowStateConfig(
        context_length=256,
        embedding_feature_dim=128,
        encoder_state_dim=64,
        encoder_num_layers=2,
        decoder_dim=32,
    )
    model = tsfm.FlowStateForPrediction(config).eval()
    history = torch.randn(91, 2, 1)
    history[12:16, 0] = torch.nan
    # Different histories and batch sizes share one plan. Changing the
    # sampling scale or encoder length must still invalidate it.
    cases = [
        (history, 12, 0.5),
        (history.neg(), 12, 0.5),
        (history[:, :1], 12, 0.5),
        (history[:, :1], 12, 1.0),
        (history, 35, 1.0),
    ]

    def predict(values, horizon, scale):
        return model(
            past_values=values,
            batch_first=False,
            prediction_length=horizon,
            scale_factor=scale,
            prediction_type="median",
        )

    references = [predict(*case) for case in cases]
    move_model_to_spyre(model, hf_flowstate, torch.float32)
    for i, (case, expected) in enumerate(zip(cases, references)):
        actual = predict(*case)
        if i == 0:
            plan = model.model.encoder._spyre_plan
            assert plan[1] is not None
        elif i in (1, 2):
            assert model.model.encoder._spyre_plan is plan
        torch.testing.assert_close(
            actual.prediction_outputs, expected.prediction_outputs
        )
        torch.testing.assert_close(actual.quantile_outputs, expected.quantile_outputs)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
        torch.testing.assert_close(
            actual.backbone_hidden_state, expected.backbone_hidden_state
        )

    # Force the same input down the long-context path without large tables.
    monkeypatch.setattr(hf_flowstate, "_MAX_RESIDENT_LENGTH", 64)
    fallback = predict(*cases[-1])
    torch.testing.assert_close(
        fallback.quantile_outputs, references[-1].quantile_outputs
    )


@pytest.mark.parametrize("family", ["FlowState", "PatchTSTFM"])
def test_load_local_forecaster(tmp_path, family, force_eager):
    tsfm = pytest.importorskip("tsfm_public")
    if family == "FlowState":
        config = tsfm.FlowStateConfig(
            embedding_feature_dim=64,
            encoder_state_dim=64,
            encoder_num_layers=1,
        )
        prediction_cls = tsfm.FlowStateForPrediction
    else:
        config = tsfm.PatchTSTFMConfig(
            context_length=256, d_model=64, n_head=1, n_layer=1
        )
        prediction_cls = tsfm.PatchTSTFMForPrediction
    prediction_cls(config).save_pretrained(tmp_path)
    model = AutoSpyreModelForTimeSeriesPrediction.from_pretrained(tmp_path)
    assert isinstance(model, prediction_cls)
    history = torch.randn(2, 81, 1)
    forecast = model(past_values=history, prediction_length=16)
    assert forecast.prediction_outputs.shape == (2, 16, 1)
    assert forecast.quantile_outputs.isfinite().all()
