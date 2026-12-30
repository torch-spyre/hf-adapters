"""Run facexlib's RetinaFace with Py-Feat's MobileNet0.25 Hub checkpoint.

Input is NCHW RGB in pixel units, minus [123, 117, 104]. The outputs are FP32
CPU tensors of anchor-wise box offsets, class probabilities, and five landmark
offsets. Anchor decoding and NMS are left to the caller.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn

from ._vision_ops import densify_depthwise_conv, fuse_conv_batch_norm, upsample_nearest
from .hf_common import DEVICE, bind_method, weak_method


def _blend(source: Tensor, lateral: Tensor) -> Tensor:
    return lateral + upsample_nearest(source, 2)


class _PredictionConv(nn.Module):
    """Keep the convolution on Spyre and the stock head's reshape on CPU."""

    def __init__(self: _PredictionConv, conv: nn.Conv2d) -> None:
        super().__init__()
        self.conv = conv
        self.conv.compile(dynamic=False, fullgraph=True)

    def forward(self: _PredictionConv, feature: Tensor) -> Tensor:
        prediction: Tensor = self.conv(feature)
        return prediction.cpu().float()


def _prepare_convolutions(model: nn.Module) -> None:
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


def _prepare_for_spyre(model: nn.Module, target: torch.device) -> None:
    _prepare_convolutions(model)
    model.bfloat16().to(target)
    for stage in model.get_submodule("body").children():
        stage.compile(dynamic=False, fullgraph=True)

    pyramid = model.get_submodule("fpn")
    for level in pyramid.children():
        level.compile(dynamic=False, fullgraph=True)
    for name in ("ssh1", "ssh2", "ssh3"):
        model.get_submodule(name).compile(dynamic=False, fullgraph=True)
    blend: Callable[[Tensor, Tensor], Tensor] = torch.compile(
        _blend, dynamic=False, fullgraph=True
    )

    def pyramid_forward(self: nn.Module, features: list[Tensor]) -> list[Tensor]:
        fine, middle, coarse = features
        coarse = self.get_submodule("output3")(coarse)
        middle = blend(coarse, self.get_submodule("output2")(middle))
        middle = self.get_submodule("merge2")(middle)
        fine = blend(middle, self.get_submodule("output1")(fine))
        fine = self.get_submodule("merge1")(fine)
        return [fine, middle, coarse]

    bind_method(pyramid, "forward", pyramid_forward)
    for name in ("BboxHead", "ClassHead", "LandmarkHead"):
        for head in model.get_submodule(name).children():
            conv = head.get_submodule("conv1x1")
            if not isinstance(conv, nn.Conv2d):
                raise TypeError("Expected a RetinaFace prediction convolution")
            head.conv1x1 = _PredictionConv(conv)


def _prepare_input(model: nn.Module) -> None:
    stock_forward = weak_method(model, "forward")

    @torch.no_grad()
    def forward(self: nn.Module, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        weight = next(self.parameters())
        if image.ndim != 4 or image.shape[1] != 3 or image.numel() == 0:
            raise ValueError(
                "Expected a non-empty NCHW image tensor with three channels"
            )
        if weight.device.type == "spyre" and any(
            size % 32 for size in image.shape[-2:]
        ):
            raise ValueError("Spyre requires image height and width divisible by 32")
        predictions: tuple[Tensor, Tensor, Tensor] = stock_forward(
            image.to(dtype=weight.dtype).to(device=weight.device)
        )
        return predictions

    bind_method(model, "forward", forward)


def load_model(
    model_path: str = "py-feat/retinaface", *, device: str = DEVICE
) -> nn.Module:
    """Load facexlib's MobileNet0.25 detector for FP32 CPU or BF16 Spyre."""
    target = torch.device(device)
    if target.type not in {"cpu", "spyre"}:
        raise ValueError(f"Unsupported RetinaFace device: {device}")
    try:
        from facexlib.detection.retinaface import RetinaFace
    except ModuleNotFoundError as error:
        if error.name != "facexlib":
            raise
        raise ImportError(
            "RetinaFace requires facexlib; install it with `uv sync --extra retinaface`."
        ) from error

    with open(hf_hub_download(model_path, "config.json"), encoding="utf-8") as stream:
        config = json.load(stream)
    if (config.get("name"), config.get("in_channel"), config.get("out_channel")) != (
        "mobilenet0.25",
        32,
        64,
    ):
        raise ValueError("Only the MobileNet0.25 RetinaFace checkpoint is supported")

    model: nn.Module = RetinaFace(network_name="mobile0.25", phase="test", device="cpu")
    model.eval()
    checkpoint = hf_hub_download(model_path, "mobilenet0.25_Final.pth")
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    if target.type == "spyre":
        _prepare_for_spyre(model, target)
    _prepare_input(model)
    return model
