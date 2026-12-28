"""Prepare stock Transformers ResNet image classifiers for Spyre inference."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from transformers import ResNetForImageClassification
from transformers.models.resnet.modeling_resnet import (
    ResNetConvLayer,
    ResNetEmbeddings,
    ResNetShortCut,
    ResNetStage,
)

from hf_adapters.hf_common import bind_method


def _stem_forward(self: ResNetEmbeddings, pixel_values: torch.Tensor) -> torch.Tensor:
    """Run the stock ReLU-to-pool path on Spyre when its spatial axes are even."""
    weight = self.embedder.convolution.weight
    hidden_states = self.embedder(pixel_values.to(weight))
    if hidden_states.device.type != "spyre":
        pooled: torch.Tensor = nn.MaxPool2d.forward(self.pooler, hidden_states)
        return pooled
    height, width = hidden_states.shape[-2:]
    if height % 2 or width % 2:
        return _max_pool_on_cpu(self.pooler, hidden_states)
    pooled = self.pooler(hidden_states)
    return pooled


def _max_pool_on_cpu(self: nn.MaxPool2d, hidden_states: torch.Tensor) -> torch.Tensor:
    """Use stock padded max pooling where native window addressing is unsupported."""
    pooled: torch.Tensor = nn.MaxPool2d.forward(self, hidden_states.cpu())
    return pooled.to(hidden_states.device)


def prepare_for_spyre(model: ResNetForImageClassification) -> None:
    """Fold eval batch norms and compile stock convolutional blocks in place."""
    if getattr(model, "_spyre_resnet_prepared", False):
        return

    for layer in model.resnet.modules():
        if isinstance(layer, (ResNetConvLayer, ResNetShortCut)):
            layer.convolution = fuse_conv_bn_eval(
                layer.convolution, layer.normalization
            )
            layer.add_module("normalization", nn.Identity())

    stem = model.resnet.embedder
    bind_method(stem, "forward", _stem_forward)
    stem.embedder.compile(dynamic=False, fullgraph=True)
    stem.pooler.compile(dynamic=False, fullgraph=True)
    for stage in model.resnet.encoder.stages:
        if not isinstance(stage, ResNetStage):
            raise TypeError(f"Expected ResNetStage, got {type(stage).__name__}")
        for block in stage.layers:
            block.compile(dynamic=False, fullgraph=True)
    model.resnet.pooler.compile(dynamic=False, fullgraph=True)
    model.classifier.compile(dynamic=False, fullgraph=True)
    setattr(model, "_spyre_resnet_prepared", True)
