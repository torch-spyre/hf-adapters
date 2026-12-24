#!/usr/bin/env python3
"""Read <list>.models from perf.yaml and emit an Actions matrix."""

import argparse
import json
from pathlib import Path

import yaml

_DEFAULT_CONFIG: Path = (
    Path(__file__).resolve().parents[2] / "tests" / "model_lists" / "perf.yaml"
)
MODEL_LISTS: tuple[str, ...] = ("nightly", "weekly")


def read_models(path: Path, model_list: str = "nightly") -> list[str]:
    """Reject invalid lists instead of silently skipping every benchmark job."""
    if model_list not in MODEL_LISTS:
        raise ValueError(
            f"unknown model list {model_list!r}; expected one of {MODEL_LISTS}"
        )
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    section: object = data.get(model_list)
    if not isinstance(section, dict):
        raise ValueError(f"{path}: {model_list} must be a mapping")
    raw_models: object = section.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError(f"{path}: {model_list}.models must be a non-empty list")

    models: list[str] = []
    for model in raw_models:
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                f"{path}: {model_list}.models entries must be non-empty strings"
            )
        if model != model.strip():
            raise ValueError(
                f"{path}: model path has surrounding whitespace: {model!r}"
            )
        if model in models:
            raise ValueError(f"{path}: duplicate {model_list} model: {model}")
        models.append(model)
    return models


def group_models_by_adapter(
    models: list[str], adapters: dict[str, str]
) -> list[dict[str, str]]:
    groups: dict[str, list[str]] = {}
    for model in models:
        adapter = adapters.get(model)
        if adapter is None:
            raise ValueError(f"{model}: no causal LM adapter in the model registry")
        groups.setdefault(adapter, []).append(model)
    return [
        {"adapter": adapter, "models": "\n".join(checkpoints)}
        for adapter, checkpoints in groups.items()
    ]


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--list",
        dest="model_list",
        choices=MODEL_LISTS,
        default="nightly",
        help="Which perf.yaml section to read (default: nightly).",
    )
    parser.add_argument("--group-by-adapter", action="store_true")
    parser.add_argument("--model", help="Select one checkpoint from the model list.")
    args: argparse.Namespace = parser.parse_args()
    try:
        models: list[str] = read_models(args.config, args.model_list)
        if args.model is not None:
            if args.model not in models:
                raise ValueError(f"{args.model}: not in {args.model_list}.models")
            models = [args.model]
        matrix: list[str] | list[dict[str, str]] = models
        if args.group_by_adapter:
            from tests.model_registry import CAUSAL_LM_MODELS

            adapters: dict[str, str] = {
                entry["path"]: entry["adapter"] for entry in CAUSAL_LM_MODELS.values()
            }
            matrix = group_models_by_adapter(models, adapters)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(matrix))


if __name__ == "__main__":
    main()
