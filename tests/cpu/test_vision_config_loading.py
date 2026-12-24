"""Vision extraction keeps root config and weights together."""

import json
from pathlib import Path
from types import ModuleType

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    BertConfig,
    Gemma3Config,
    Mistral3Config,
    PixtralVisionConfig,
    PixtralVisionModel,
    PretrainedConfig,
    PreTrainedModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)

from hf_adapters import hf_pixtral_vision, hf_siglip_vision


@pytest.mark.parametrize(
    ("adapter", "config", "tower_cls", "prefix"),
    [
        (
            hf_pixtral_vision,
            Mistral3Config(
                vision_config=PixtralVisionConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    image_size=8,
                    patch_size=2,
                )
            ),
            PixtralVisionModel,
            "model.vision_tower.",
        ),
        (
            hf_siglip_vision,
            Gemma3Config(
                vision_config=SiglipVisionConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    image_size=8,
                    patch_size=2,
                )
            ),
            SiglipVisionModel,
            "model.vision_tower.vision_model.",
        ),
    ],
    ids=["pixtral", "siglip"],
)
def test_vision_loader_uses_root_config_and_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter: ModuleType,
    config: PretrainedConfig,
    tower_cls: type[PreTrainedModel],
    prefix: str,
) -> None:
    config.save_pretrained(tmp_path)
    BertConfig().save_pretrained(tmp_path / "0_Transformer")
    (tmp_path / "modules.json").write_text(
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
    reference: PreTrainedModel = tower_cls(config.vision_config)
    weights: dict[str, torch.Tensor] = {
        prefix + name: tensor for name, tensor in reference.state_dict().items()
    }
    save_file(weights, tmp_path / "vision.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "vision.safetensors")}),
        encoding="utf-8",
    )

    def download(repo_id: str, filename: str, **kwargs: object) -> str:
        assert repo_id == str(tmp_path)
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    loaded: PreTrainedModel = adapter.load_hf_model(tmp_path, dtype=torch.float16)

    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(
            tensor, reference.state_dict()[name].to(torch.float16)
        )
    assert not loaded.training
    assert all(not parameter.requires_grad for parameter in loaded.parameters())
