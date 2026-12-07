#!/usr/bin/env python3
"""Read <list>.models from perf.yaml and emit a JSON model list for Actions."""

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
    args: argparse.Namespace = parser.parse_args()
    try:
        models: list[str] = read_models(args.config, args.model_list)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(models))


if __name__ == "__main__":
    main()
