import runpy
from collections.abc import Callable
from pathlib import Path

from tests.model_registry import IMAGE_CLASSIFICATION_PATHS

_GENERATOR = (
    Path(__file__).resolve().parents[1] / ".github/scripts/generate_test_matrix.py"
)
_MATRIX_FUNCTIONS = runpy.run_path(str(_GENERATOR))
generate_matrices: Callable[..., dict[str, list[str]]] = _MATRIX_FUNCTIONS[
    "generate_matrices"
]
format_for_github_actions: Callable[[dict[str, list[str]]], dict[str, str]] = (
    _MATRIX_FUNCTIONS["format_for_github_actions"]
)


def test_image_classifiers_get_their_own_matrix() -> None:
    matrices = generate_matrices()
    assert matrices["image_classification"] == IMAGE_CLASSIFICATION_PATHS
    assert "microsoft/resnet-50" in matrices["image_classification"]
    assert "microsoft/resnet-50" not in matrices["vision"]
    assert "microsoft/resnet-50" not in matrices["combined"]


def test_image_classification_matrix_honors_filters() -> None:
    checkpoint = "microsoft/resnet-50"
    selected = generate_matrices(only_models=[checkpoint])
    assert selected["image_classification"] == [checkpoint]
    assert format_for_github_actions(selected)["image_classification_matrix"] == (
        '["microsoft/resnet-50"]'
    )
    excluded = generate_matrices(only_models=[checkpoint], exclude_models=[checkpoint])
    assert format_for_github_actions(excluded)["image_classification_matrix"] == "[]"
