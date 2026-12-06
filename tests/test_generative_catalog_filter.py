"""Offline tests for encoder-only exclusions; run with --noconftest."""

from types import ModuleType
from unittest.mock import Mock

import pytest
from huggingface_hub import ModelInfo
from transformers import (
    BertConfig,
    CamembertConfig,
    CLIPConfig,
    DistilBertConfig,
    LlamaConfig,
    ModernBertConfig,
    MPNetConfig,
    PretrainedConfig,
    RobertaConfig,
    SiglipConfig,
    XLMRobertaConfig,
)

from hf_adapters import _model_loading
from hf_adapters.auto_spyre_model import ARCH_TO_ADAPTER_MODULE_MAPPING
from utils import fetch_top_generative_models as generative
from utils import hf_model_catalog as catalog


def _model(model_id: str = "org/model") -> ModelInfo:
    return ModelInfo(
        id=model_id,
        config={"architectures": ["Model"]},
        library_name="transformers",
        siblings=[{"rfilename": "model.safetensors"}],
    )


@pytest.fixture(autouse=True)
def config_request(monkeypatch: pytest.MonkeyPatch) -> Mock:
    request = Mock(return_value=LlamaConfig())
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)
    monkeypatch.setattr(_model_loading, "cached_file", Mock(return_value=None))
    return request


@pytest.mark.parametrize(
    "config",
    [
        BertConfig(),
        CamembertConfig(),
        CLIPConfig(),
        DistilBertConfig(),
        ModernBertConfig(),
        MPNetConfig(),
        RobertaConfig(),
        SiglipConfig(),
        XLMRobertaConfig(),
    ],
    ids=lambda config: type(config).__name__,
)
def test_encoder_only_models_are_rejected(
    config: PretrainedConfig, config_request: Mock
) -> None:
    config_request.return_value = config

    assert generative.keep(_model(), "test-token") == (
        False,
        "generation is not supported for encoder-only architectures",
    )
    config_request.assert_any_call(
        "org/model", subfolder="", token="test-token", trust_remote_code=False
    )


@pytest.mark.parametrize("config", [LlamaConfig(), PretrainedConfig()])
def test_decoder_and_unregistered_models_remain_eligible(
    config: PretrainedConfig, config_request: Mock
) -> None:
    config_request.return_value = config

    assert generative.keep(_model(), False) == (True, "")


def test_architecture_override_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, config_request: Mock
) -> None:
    config_request.return_value = BertConfig(architectures=["CustomGenerator"])
    monkeypatch.setitem(
        ARCH_TO_ADAPTER_MODULE_MAPPING, "CustomGenerator", ModuleType("generator")
    )

    assert generative.keep(_model(), False) == (True, "")


def test_cheap_rejection_skips_config_lookup(config_request: Mock) -> None:
    model: ModelInfo = _model()
    model.gated = True

    assert generative.keep(model, False) == (False, "model is gated")
    config_request.assert_not_called()


def test_catalog_excludes_encoders_and_reports_the_reason(
    config_request: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    configs: dict[str, PretrainedConfig] = {
        "org/encoder": BertConfig(),
        "org/decoder": LlamaConfig(),
    }

    def load_config(model_id: str, **kwargs: object) -> PretrainedConfig:
        return configs[model_id]

    config_request.side_effect = load_config
    rows: list[dict[str, object]] = catalog.build_catalog(
        fetch_fn=lambda limit: [_model(model_id) for model_id in configs],
        filter_fn=lambda model: generative.keep(model, False),
        limit=1,
        output_csv=None,
        label="generative",
        token=False,
    )

    assert [row["model_id"] for row in rows] == ["org/decoder"]
    assert rows[0]["rank"] == 1
    assert "1 - generation is not supported for encoder-only architectures" in (
        capsys.readouterr().out
    )
