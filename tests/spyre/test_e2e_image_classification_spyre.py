import pytest
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from hf_adapters import AutoSpyreModelForImageClassification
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
