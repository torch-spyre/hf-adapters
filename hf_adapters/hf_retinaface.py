"""Spyre inference for Py-Feat's RetinaFace MobileNet0.25 Hub checkpoint.

The checkpoint is a PyTorch state dict, not a Transformers model. Module names
match the Py-Feat v0.6 checkpoint; CPU inference follows its original forward.
Input follows Py-Feat: NCHW RGB in pixel units, minus [123, 117, 104]. The
outputs are anchor-wise box offsets, class probabilities (background, face),
and five landmark offsets on CPU, ready for the caller's anchor decoding and NMS.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from torch.nn import functional as F

from ._vision_ops import densify_depthwise_conv, fuse_conv_batch_norm, upsample_nearest
from .hf_common import DEVICE


def _conv_layers(
    source: int,
    target: int,
    kernel: int,
    stride: int = 1,
    groups: int = 1,
    activate: bool = True,
) -> list[nn.Module]:
    layers: list[nn.Module] = [
        nn.Conv2d(
            source, target, kernel, stride, kernel // 2, groups=groups, bias=False
        ),
        nn.BatchNorm2d(target),
    ]
    if activate:
        layers.append(nn.LeakyReLU(0.1))
    return layers


def _mobile_stage(source: int, blocks: list[tuple[int, int]]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for target, stride in blocks:
        layers.append(
            nn.Sequential(
                *_conv_layers(source, source, 3, stride, groups=source),
                *_conv_layers(source, target, 1),
            )
        )
        source = target
    return nn.Sequential(*layers)


class _Pyramid(nn.Module):
    def __init__(self: _Pyramid) -> None:
        super().__init__()
        self.output1 = nn.Sequential(*_conv_layers(64, 64, 1))
        self.output2 = nn.Sequential(*_conv_layers(128, 64, 1))
        self.output3 = nn.Sequential(*_conv_layers(256, 64, 1))
        self.merge1 = nn.Sequential(*_conv_layers(64, 64, 3))
        self.merge2 = nn.Sequential(*_conv_layers(64, 64, 3))
        self._blend: Callable[[Tensor, Tensor], Tensor] = _blend

    def forward(
        self: _Pyramid, features: tuple[Tensor, Tensor, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        fine, middle, coarse = features
        coarse = self.output3(coarse)
        middle = self.merge2(self._blend(coarse, self.output2(middle)))
        fine = self.merge1(self._blend(middle, self.output1(fine)))
        return fine, middle, coarse


def _blend(source: Tensor, lateral: Tensor) -> Tensor:
    if source.device.type == "spyre":
        return lateral + upsample_nearest(source, 2)
    return lateral + F.interpolate(source, size=lateral.shape[-2:], mode="nearest")


class _Context(nn.Module):
    def __init__(self: _Context) -> None:
        super().__init__()
        self.conv3X3 = nn.Sequential(*_conv_layers(64, 32, 3, activate=False))
        self.conv5X5_1 = nn.Sequential(*_conv_layers(64, 16, 3))
        self.conv5X5_2 = nn.Sequential(*_conv_layers(16, 16, 3, activate=False))
        self.conv7X7_2 = nn.Sequential(*_conv_layers(16, 16, 3))
        self.conv7x7_3 = nn.Sequential(*_conv_layers(16, 16, 3, activate=False))

    def forward(self: _Context, feature: Tensor) -> Tensor:
        stem = self.conv5X5_1(feature)
        branches = (
            self.conv3X3(feature),
            self.conv5X5_2(stem),
            self.conv7x7_3(self.conv7X7_2(stem)),
        )
        return torch.cat(branches, dim=1).relu()


class _Head(nn.Module):
    def __init__(self: _Head, values: int) -> None:
        super().__init__()
        self.conv1x1 = nn.Conv2d(64, 2 * values, 1)

    def forward(self: _Head, feature: Tensor) -> Tensor:
        output: Tensor = self.conv1x1(feature)
        return output


class RetinaFace(nn.Module):
    """Inference network for the MobileNet0.25 checkpoint (two anchors per cell)."""

    def __init__(self: RetinaFace) -> None:
        super().__init__()
        self.body = nn.ModuleDict(
            {
                "stage1": nn.Sequential(
                    nn.Sequential(*_conv_layers(3, 8, 3, 2)),
                    *_mobile_stage(8, [(16, 1), (32, 2), (32, 1), (64, 2), (64, 1)]),
                ),
                "stage2": _mobile_stage(64, [(128, 2)] + [(128, 1)] * 5),
                "stage3": _mobile_stage(128, [(256, 2), (256, 1)]),
            }
        )
        self.fpn = _Pyramid()
        self.ssh1, self.ssh2, self.ssh3 = _Context(), _Context(), _Context()
        self.BboxHead = nn.ModuleList(_Head(4) for _ in range(3))
        self.ClassHead = nn.ModuleList(_Head(2) for _ in range(3))
        self.LandmarkHead = nn.ModuleList(_Head(10) for _ in range(3))
        self._heads: Callable[
            [tuple[Tensor, Tensor, Tensor]], tuple[tuple[Tensor, Tensor, Tensor], ...]
        ] = self._project_heads

    def _extract_features(
        self: RetinaFace, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        fine = self.body["stage1"](image)
        middle = self.body["stage2"](fine)
        coarse = self.body["stage3"](middle)
        fine, middle, coarse = self.fpn((fine, middle, coarse))
        return self.ssh1(fine), self.ssh2(middle), self.ssh3(coarse)

    def _project_heads(
        self: RetinaFace, features: tuple[Tensor, Tensor, Tensor]
    ) -> tuple[tuple[Tensor, Tensor, Tensor], ...]:
        return tuple(
            (
                heads[0](features[0]),
                heads[1](features[1]),
                heads[2](features[2]),
            )
            for heads in (self.BboxHead, self.ClassHead, self.LandmarkHead)
        )

    @torch.no_grad()
    def forward(self: RetinaFace, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        weight = next(self.parameters())
        if image.ndim != 4 or image.shape[1] != 3 or image.numel() == 0:
            raise ValueError(
                "Expected a non-empty NCHW image tensor with three channels"
            )
        if weight.device.type == "spyre" and any(
            size % 32 for size in image.shape[-2:]
        ):
            raise ValueError("Spyre requires image height and width divisible by 32")
        image = image.to(dtype=weight.dtype).to(device=weight.device)
        boxes, scores, landmarks = self._heads(self._extract_features(image))
        return (
            _flatten(boxes, 4),
            _flatten(scores, 2).softmax(dim=-1),
            _flatten(landmarks, 10),
        )


def _flatten(maps: tuple[Tensor, Tensor, Tensor], values: int) -> Tensor:
    return torch.cat(
        [
            tensor.cpu()
            .float()
            .permute(0, 2, 3, 1)
            .reshape(tensor.shape[0], -1, values)
            for tensor in maps
        ],
        dim=1,
    )


def _prepare_convolutions(model: RetinaFace) -> None:
    for parent in model.modules():
        if not isinstance(parent, nn.Sequential):
            continue
        for index, child in enumerate(parent):
            if not isinstance(child, nn.Conv2d):
                continue
            if child.groups > 1:
                parent[index] = densify_depthwise_conv(child)
            if index + 1 < len(parent):
                fuse_conv_batch_norm(parent, str(index), str(index + 1))


def load_model(
    model_path: str = "py-feat/retinaface", *, device: str = DEVICE
) -> RetinaFace:
    """Load the Hub weights and prepare the convolutional graph for CPU or Spyre."""
    target = torch.device(device)
    if target.type not in {"cpu", "spyre"}:
        raise ValueError(f"Unsupported RetinaFace device: {device}")
    with open(hf_hub_download(model_path, "config.json"), encoding="utf-8") as stream:
        config = json.load(stream)
    if (config.get("name"), config.get("in_channel"), config.get("out_channel")) != (
        "mobilenet0.25",
        32,
        64,
    ):
        raise ValueError("Only the MobileNet0.25 RetinaFace checkpoint is supported")
    model = RetinaFace().eval()
    checkpoint = hf_hub_download(model_path, "mobilenet0.25_Final.pth")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    if target.type == "spyre":
        _prepare_convolutions(model)
        model.bfloat16().to(target)
        for stage in model.body.values():
            stage.compile(dynamic=False, fullgraph=True)
        for level in (*model.fpn.children(), model.ssh1, model.ssh2, model.ssh3):
            level.compile(dynamic=False, fullgraph=True)
        model.fpn._blend = torch.compile(_blend, dynamic=False, fullgraph=True)
        model._heads = torch.compile(
            model._project_heads, dynamic=False, fullgraph=True
        )
    return model
