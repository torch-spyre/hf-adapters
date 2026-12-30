import pytest
import torch
from huggingface_hub import hf_hub_download

from hf_adapters.hf_retinaface import load_model
from tests.model_registry import OBJECT_DETECTION_PATHS


def _check_pyfeat_reference(predictions: tuple[torch.Tensor, ...]) -> None:
    """Spot-check each feature level against Py-Feat v0.6.2's FP32 RetinaFace.

    These values use the published Hub weights and the seeded input below, so
    offline CI can check the stock facexlib reference without installing Py-Feat.
    """
    anchors = [481, 1079, 1139]
    boxes, scores, landmarks = predictions
    for result, expected in (
        (boxes[0, anchors, 2], [-2.387320, -0.933719, -0.368656]),
        (scores[0, anchors, 1], [0.000958, 0.000815, 0.001416]),
        (landmarks[0, anchors, 7], [0.670996, 0.843543, 0.863332]),
    ):
        torch.testing.assert_close(
            result, result.new_tensor(expected), atol=0.0001, rtol=0.001
        )


@pytest.mark.model_harness("object_detection")
@pytest.mark.parametrize("model_path", OBJECT_DETECTION_PATHS)
@torch.inference_mode()
def test_object_detection_spyre(model_path: str) -> None:
    from facexlib.detection.retinaface import RetinaFace

    height, width = 160, 192
    image: torch.Tensor = (
        torch.randn(1, 3, height, width, generator=torch.Generator().manual_seed(1048))
        * 25
    )
    cpu_model: torch.nn.Module = RetinaFace(
        network_name="mobile0.25", phase="test", device="cpu"
    ).eval()
    checkpoint = hf_hub_download(model_path, "mobilenet0.25_Final.pth")
    cpu_model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    reference: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = cpu_model(image)
    _check_pyfeat_reference(reference)
    model = load_model(model_path, device="spyre")
    assert next(model.parameters()).device.type == "spyre"
    actual = model(image)
    anchors = 2 * sum((height // stride) * (width // stride) for stride in (8, 16, 32))
    for name, values, expected, result in zip(
        ("boxes", "scores", "landmarks"), (4, 2, 10), reference, actual, strict=True
    ):
        assert result.shape == expected.shape == (1, anchors, values), name
        assert result.device.type == "cpu" and result.dtype == torch.float32, name
        assert torch.isfinite(result).all(), name
        torch.testing.assert_close(result, expected, atol=0.15, rtol=0.05)
    torch.testing.assert_close(actual[1].sum(dim=-1), torch.ones(1, anchors))
