from unittest.mock import patch

import pytest
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from hf_adapters import AutoSpyreModelForImageClassification, hf_resnet
from tests._hub_fixtures import SMOKE_TEST_IMAGES, dataset_revision
from tests.model_registry import IMAGE_CLASSIFICATION_PATHS


@pytest.mark.model_harness("image_classification")
@pytest.mark.parametrize("model_path", IMAGE_CLASSIFICATION_PATHS)
@torch.inference_mode()
def test_image_classification_spyre(model_path: str) -> None:
    processor = AutoImageProcessor.from_pretrained(model_path, backend="pil")
    reference = AutoModelForImageClassification.from_pretrained(
        model_path, dtype=torch.float32
    ).eval()
    expected_by_fixture: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    fixtures_by_label = {fixture["label"]: fixture for fixture in SMOKE_TEST_IMAGES}
    for label in ("cat", "car"):
        fixture = fixtures_by_label[label]
        repo_id: str = fixture["repo_id"]
        filename: str = fixture["filename"]
        image_path = hf_hub_download(
            repo_id,
            filename,
            repo_type=fixture["repo_type"],
            revision=dataset_revision(repo_id),
        )
        with Image.open(image_path) as image:
            pixels = processor(images=image.convert("RGB"), return_tensors="pt")[
                "pixel_values"
            ]
        expected_by_fixture[filename] = pixels, reference(pixels).logits

    model = AutoSpyreModelForImageClassification.from_pretrained(model_path)
    assert next(model.parameters()).device.type == "spyre"
    for filename, (pixels, expected) in expected_by_fixture.items():
        actual = model(pixel_values=pixels).logits
        assert actual.device.type == "spyre"
        assert actual.shape == expected.shape == (1, reference.config.num_labels)
        actual_cpu = actual.float().cpu()
        assert torch.isfinite(actual_cpu).all()
        cosine = torch.nn.functional.cosine_similarity(actual_cpu, expected).item()
        print(f"{filename}: logits cosine={cosine:.6f}")
        assert cosine >= 0.99, filename
        assert torch.equal(actual_cpu.argmax(dim=-1), expected.argmax(dim=-1)), filename


@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@torch.inference_mode()
def test_resnet_stem_pool_spyre() -> None:
    model_path = "microsoft/resnet-50"
    reference = AutoModelForImageClassification.from_pretrained(
        model_path, dtype=torch.float32
    ).eval()
    inputs = {
        size: torch.linspace(-2, 2, steps=3 * size * size).view(1, 3, size, size)
        for size in (224, 222)
    }
    expected = {
        size: reference.resnet.embedder(pixels) for size, pixels in inputs.items()
    }
    model = AutoSpyreModelForImageClassification.from_pretrained(model_path)
    with patch.object(
        hf_resnet, "_max_pool_on_cpu", wraps=hf_resnet._max_pool_on_cpu
    ) as host_pool:
        even = model.resnet.embedder(inputs[224])
        host_pool.assert_not_called()
        odd = model.resnet.embedder(inputs[222])
        host_pool.assert_called_once()

    for size, actual in ((224, even), (222, odd)):
        assert actual.device.type == "spyre"
        actual_cpu = actual.cpu().float()
        assert actual_cpu.shape == expected[size].shape
        cosine = torch.nn.functional.cosine_similarity(
            actual_cpu.flatten(), expected[size].flatten(), dim=0
        )
        assert cosine.item() >= 0.999, size
