import pytest
import torch

from hf_adapters.hf_retinaface import load_model
from tests.model_registry import OBJECT_DETECTION_MODELS


@pytest.mark.model_harness("object_detection")
@pytest.mark.parametrize(
    "model_path", [model["path"] for model in OBJECT_DETECTION_MODELS.values()]
)
def test_retinaface_compare_spyre(model_path: str) -> None:
    image = (
        torch.randn(1, 3, 160, 192, generator=torch.Generator().manual_seed(1048)) * 25
    )
    cpu = load_model(model_path, device="cpu")(image)
    spyre = load_model(model_path, device="spyre")(image)
    anchors = 2 * sum((160 // stride) * (192 // stride) for stride in (8, 16, 32))
    for reference, actual, values in zip(cpu, spyre, (4, 2, 10), strict=True):
        assert actual.shape == (1, anchors, values)
        assert actual.device.type == "cpu"
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, reference, atol=0.15, rtol=0.05)
    torch.testing.assert_close(spyre[1].sum(dim=-1), torch.ones(1, anchors))
