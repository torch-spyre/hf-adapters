"""Offline config-layout regressions; run with --noconftest."""

import json
from pathlib import Path

import pytest
from huggingface_hub import ModelInfo
from transformers import BertConfig, GPT2Config, LlamaConfig, PretrainedConfig

from hf_adapters._model_loading import load_model_config
from utils.fetch_top_generative_models import keep
from utils.hf_model_catalog import contains_remote_code, get_config_type


def _write_layout(path: Path) -> None:
    (path / "modules.json").write_text(
        json.dumps(
            [
                {
                    "type": "sentence_transformers.models.Transformer",
                    "path": "0_Transformer",
                }
            ]
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("subfolder", "expected_type"),
    [(None, BertConfig), ("", LlamaConfig), ("alternate", GPT2Config)],
)
def test_explicit_subfolder_overrides_discovery(
    tmp_path: Path,
    subfolder: str | None,
    expected_type: type[PretrainedConfig],
) -> None:
    LlamaConfig().save_pretrained(tmp_path)
    BertConfig().save_pretrained(tmp_path / "0_Transformer")
    GPT2Config().save_pretrained(tmp_path / "alternate")
    _write_layout(tmp_path)

    config: PretrainedConfig = load_model_config(
        tmp_path, subfolder=subfolder, token=False, trust_remote_code=False
    )

    assert type(config) is expected_type


def test_catalog_classifies_nested_config_without_a_root_config(tmp_path: Path) -> None:
    BertConfig().save_pretrained(tmp_path / "0_Transformer")
    _write_layout(tmp_path)
    model = ModelInfo(
        id=str(tmp_path),
        config={"model_type": "bert"},
        library_name="sentence-transformers",
        siblings=[{"rfilename": "model.safetensors"}],
    )

    assert contains_remote_code(model, False) is False
    assert get_config_type(str(tmp_path), False) == "BertConfig"
    assert keep(model, False) == (
        False,
        "generation is not supported for encoder-only architectures",
    )
