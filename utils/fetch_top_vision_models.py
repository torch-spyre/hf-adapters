"""Fetch the top vision-language models from Hugging Face, ranked by downloads or trending score.

"Vision" here means the multimodal image+text -> text models our ``kind="vlm"``
adapters target (``AutoSpyreModelForImageTextToText``), which the Hub files under
the ``image-text-to-text`` pipeline tag. Bare vision towers (``kind="tower"``:
CLIP, SigLIP, ViT encoders) are not part of this catalog.

On top of the shared gates (baseline, gated, loadable weights, remote code), the
keep predicate applies three vision-specific checks:

1. **Image-text-to-text loadable** — the config's ``model_type`` is in
   transformers' ``MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES``, the class family
   ``AutoSpyreModelForImageTextToText`` loads.
2. **Has a vision component** — the checkpoint's ``config.json`` carries a
   ``vision_config``. The ``config`` returned by ``list_models`` is trimmed to
   ``architectures`` / ``model_type`` / ``tokenizer_config``, so this reads the
   full file (already in the local HF cache from the remote-code check). Drops
   text-only checkpoints carrying the tag, and encoder-free designs such as Fuyu.
3. **Still-image primary input** — no video / omni marker in ``model_type`` or
   ``architectures``. Deliberately *not* keyed on ``audio_config`` /
   ``video_token_id``: image-first VLMs we support (Gemma 4, Muse Glimmer) carry
   those fields too.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import ModelInfo
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
)

from utils.fetch_curated_models_metadata import _create_fetch_metadata, keep_all
from utils.hf_model_catalog import (
    EXPAND_FIELDS,
    RESOURCES_DIR,
    Ranking,
    _guarded,
    _retry_hub_call,
    build_catalog,
    contains_remote_code,
    has_loadable_weights,
    is_baseline_keep,
    with_transient_retry,
)
from utils.utilities import ts

VISION_PIPELINE_TAG: str = "image-text-to-text"

# Over-fetch factor: image-text-to-text is dense with GGUF/MLX/ONNX re-uploads,
# gated repos and trust_remote_code checkpoints, all dropped by ``keep``.
OVER_FETCH_FACTOR: float = 3.5

# Substrings (in model_type or architectures) marking a model whose primary input
# is video or several modalities rather than still images.
NON_IMAGE_PRIMARY_SUBSTRINGS: tuple[str, ...] = ("video", "omni")


def _create_fetch(ranking: Ranking) -> Callable[[HfApi, int], list[ModelInfo]]:
    """Build a ``_fetch``-shaped callable that ranks image-text-to-text models by *ranking*."""

    def _fetch(api: HfApi, limit: int) -> list[ModelInfo]:
        """Top image-text-to-text models by *ranking* (over-fetched to absorb the
        entries dropped by the filter).

        Retries HTTP 429 and transient gateway errors via ``with_transient_retry``;
        permanent failures propagate.
        """
        print(
            f"{ts()} Fetching top {limit} {VISION_PIPELINE_TAG} models by {ranking}..."
        )
        return with_transient_retry(
            lambda: api.list_models(
                pipeline_tag=VISION_PIPELINE_TAG,
                sort=ranking,
                limit=int(limit * OVER_FETCH_FACTOR),
                expand=EXPAND_FIELDS,
            ),
            description=f"list_models[{VISION_PIPELINE_TAG}, sort={ranking}]",
        )

    return _fetch


def _model_type(model: ModelInfo) -> str:
    """The ``model_type`` from the Hub's trimmed config ('' when absent)."""
    config: dict[str, Any] = model.config or {}
    return config.get("model_type") or ""


def _is_image_text_to_text_loadable(model: ModelInfo) -> bool:
    """True if transformers maps this ``model_type`` to an image-text-to-text class."""
    return _model_type(model) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES


def _is_non_image_primary(model: ModelInfo) -> bool:
    """True if ``model_type`` / ``architectures`` mark a video- or omni-first model."""
    config: dict[str, Any] = model.config or {}
    architectures: list[str] = config.get("architectures") or []
    haystack: str = " ".join([_model_type(model), *architectures]).lower()
    return any(sub in haystack for sub in NON_IMAGE_PRIMARY_SUBSTRINGS)


def _has_vision_config(model: ModelInfo, token: str | bool) -> bool:
    """True if the checkpoint's full ``config.json`` declares a ``vision_config``."""
    config_path: str = _retry_hub_call(
        lambda: hf_hub_download(model.id, "config.json", token=token),
        description=f"config.json[{model.id}]",
    )
    with open(config_path, encoding="utf-8") as f:
        config: dict[str, Any] = json.load(f)
    return bool(config.get("vision_config"))


def keep(model: ModelInfo, token: str | bool) -> tuple[bool, str]:
    """Keep predicate for the vision fetcher.

    Ordering matters: the cheap metadata-only checks run first, and the
    ``config.json`` read runs last, after the remote-code check has cached it.
    Returns a (keep, reason) tuple where reason describes why the model was
    rejected (empty string when kept).
    """
    try:
        keep_flag, reason = is_baseline_keep(model)
        if not keep_flag:
            return False, reason
    except Exception:
        return False, "exception during is_baseline_keep"

    checks: list[tuple[Callable[[], bool], str, str]] = [
        (
            lambda: not _is_image_text_to_text_loadable(model),
            "_is_image_text_to_text_loadable",
            "model_type not loadable as image-text-to-text",
        ),
        (
            lambda: _is_non_image_primary(model),
            "_is_non_image_primary",
            "video / omni model (primary input is not still images)",
        ),
        (lambda: model.gated, "model.gated", "model is gated"),
        (
            lambda: not has_loadable_weights(model),
            "has_loadable_weights",
            "no loadable weights",
        ),
        (
            lambda: contains_remote_code(model),
            "contains_remote_code",
            "requires trust_remote_code",
        ),
        (
            lambda: not _has_vision_config(model, token),
            "_has_vision_config",
            "no vision_config in config.json",
        ),
    ]
    for predicate, name, rejection in checks:
        result, err = _guarded(predicate, name)
        if err:
            return False, err
        if result:
            return False, rejection

    return True, ""


def _fetch_vision_models(
    fetcher: Callable[[HfApi, int], list[ModelInfo]],
    keeper: Callable[[ModelInfo, str | bool], tuple[bool, str]],
    limit: int,
    output_csv: Path | str | None = None,
) -> list[dict[str, object]]:
    token: str | bool = os.environ.get("HF_TOKEN") or False
    api: HfApi = HfApi(token=token)
    return build_catalog(
        fetch_fn=lambda lim: fetcher(api, lim),
        filter_fn=lambda m: keeper(m, token),
        limit=limit,
        output_csv=output_csv,
        label="vision",
        # Small VLMs are commonly sized in millions (e.g. SmolVLM-256M/-500M).
        allow_millions=True,
        token=token,
    )


def fetch_top_vision_models(
    limit: int,
    output_csv: Path | str | None = None,
    ranking: Ranking = "downloads",
) -> list[dict[str, object]]:
    """Top *limit* vision-language models by *ranking*, counted after ``keep``."""
    return _fetch_vision_models(
        fetcher=_create_fetch(ranking),
        keeper=keep,
        limit=limit,
        output_csv=output_csv,
    )


def fetch_curated_vision_models_metadata(
    model_ids: list[str], output_csv: Path | str | None = None
) -> list[dict[str, object]]:
    """Catalog rows for explicitly named vision models (curated + registry).

    Uses ``keep_all``: an id requested by name bypasses the ranked scan's gates,
    including the three vision-specific checks.
    """
    return _fetch_vision_models(
        fetcher=_create_fetch_metadata(model_ids),
        keeper=keep_all,
        limit=len(model_ids),
        output_csv=output_csv,
    )


if __name__ == "__main__":
    limit_: int = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    fetch_top_vision_models(
        limit=limit_, output_csv=RESOURCES_DIR / "top_vision_models.csv"
    )
