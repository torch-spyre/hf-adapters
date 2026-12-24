from typing import Any

import pytest
import torch
from torch import nn
from transformers import ResNetConfig, ResNetForImageClassification

from hf_adapters import hf_resnet


def test_resnet_preserves_stock_output(monkeypatch: pytest.MonkeyPatch) -> None:
    compiled: list[nn.Module] = []

    def record_compile(module: nn.Module, *args: Any, **kwargs: Any) -> None:
        compiled.append(module)
        assert kwargs == {"dynamic": False, "fullgraph": True}

    monkeypatch.setattr(nn.Module, "compile", record_compile)
    torch.manual_seed(50)
    config = ResNetConfig(
        embedding_size=8, hidden_sizes=[16, 32], depths=[2, 1], num_labels=10
    )
    model = ResNetForImageClassification(config).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.uniform_(-0.1, 0.1)
                module.running_var.uniform_(0.5, 1.5)
        pixels = torch.randn(2, 3, 37, 35)
        expected = model(pixels, output_hidden_states=True)
        hf_resnet.prepare_for_spyre(model)
        hf_resnet.prepare_for_spyre(model)
        actual = model(pixel_values=pixels, output_hidden_states=True)
        tuple_output = model(pixels, return_dict=False)

    assert len(compiled) == sum(config.depths) + 3
    assert not any(isinstance(module, nn.BatchNorm2d) for module in model.modules())
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(tuple_output[0], expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
