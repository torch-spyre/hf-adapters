"""Fetch the top generative models from Hugging Face, ranked by downloads or trending score."""

import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable

from huggingface_hub import HfApi
from huggingface_hub.hf_api import ModelInfo
from transformers import PretrainedConfig

from utils.fetch_curated_models_metadata import _create_fetch_metadata, keep_all
from utils.hf_model_catalog import (
    EXPAND_FIELDS,
    RESOURCES_DIR,
    Ranking,
    _guarded,
    build_catalog,
    contains_remote_code,
    has_loadable_weights,
    is_baseline_keep,
    retry_hub_call,
    with_transient_retry,
)
from utils.utilities import ts


def _create_fetch(ranking: Ranking) -> Callable[[HfApi, int], list[ModelInfo]]:
    """Build a ``_fetch``-shaped callable that ranks text-generation models by *ranking*."""

    def _fetch(api: HfApi, limit: int) -> list[ModelInfo]:
        """Top text-generation models by *ranking* (over-fetched to absorb the
        GGUF/MLX entries dropped by the filter).

        Retries HTTP 429 and transient gateway errors via ``with_transient_retry``;
        permanent failures propagate.
        """
        print(f"{ts()} Fetching top {limit} text-generation models by {ranking}...")
        return with_transient_retry(
            lambda: api.list_models(
                pipeline_tag="text-generation",
                sort=ranking,
                limit=int(limit * 3.5),
                expand=EXPAND_FIELDS,
            ),
            description=f"list_models[text-generation, sort={ranking}]",
        )

    return _fetch


def _is_encoder_only(model: ModelInfo, token: str | bool) -> bool:
    """Check the selected adapter's flag without running Spyre validation."""
    from hf_adapters._model_loading import load_model_config
    from hf_adapters.auto_spyre_model import (
        ARCH_TO_ADAPTER_MODULE_MAPPING,
        CONFIG_TO_ADAPTER_MODULE_MAPPING,
    )

    config: PretrainedConfig = retry_hub_call(
        lambda: load_model_config(
            model.id,
            token=token,
            trust_remote_code=False,
        ),
        description=f"config[{model.id}]",
    )
    module: ModuleType | None = CONFIG_TO_ADAPTER_MODULE_MAPPING.get(type(config))
    for architecture in config.architectures or []:
        if architecture in ARCH_TO_ADAPTER_MODULE_MAPPING:
            module = ARCH_TO_ADAPTER_MODULE_MAPPING[architecture]
            break
    return bool(getattr(module, "_is_encoder_only", False))


def keep(model: ModelInfo, token: str | bool) -> tuple[bool, str]:
    """Keep predicate for the generative fetcher.

    Ordering matters: the cheap metadata-only checks run first.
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
            lambda: _is_encoder_only(model, token),
            "_is_encoder_only",
            "generation is not supported for encoder-only architectures",
        ),
    ]
    for predicate, name, rejection in checks:
        result, err = _guarded(predicate, name)
        if err:
            return False, err
        if result:
            return False, rejection

    return True, ""


def _fetch_generative_models(
    fetcher: Callable[[HfApi, int], list[ModelInfo]],
    keeper: Callable[[ModelInfo, str | bool], tuple[bool, str]],
    limit: int,
    output_csv: Path | str | None = None,
) -> list[dict]:
    token: str | bool = os.environ.get("HF_TOKEN") or False
    api: HfApi = HfApi(token=token)
    return build_catalog(
        fetch_fn=lambda lim: fetcher(api, lim),
        filter_fn=lambda m: keeper(m, token),
        limit=limit,
        output_csv=output_csv,
        label="generative",
        token=token,
    )


def fetch_top_generative_models(
    limit: int,
    output_csv: Path | str | None = None,
    ranking: Ranking = "downloads",
) -> list[dict[str, object]]:
    """Top *limit* generative models by *ranking*, counted after ``keep``."""
    return _fetch_generative_models(
        fetcher=_create_fetch(ranking),
        keeper=keep,
        limit=limit,
        output_csv=output_csv,
    )


def fetch_curated_generative_models_metadata(
    model_ids: list[str], output_csv: Path | str | None = None
) -> list[dict[str, object]]:
    return _fetch_generative_models(
        fetcher=_create_fetch_metadata(model_ids),
        keeper=keep_all,
        limit=len(model_ids),
        output_csv=output_csv,
    )


if __name__ == "__main__":
    limit_: int = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    fetch_top_generative_models(
        limit=limit_, output_csv=RESOURCES_DIR / "top_generative_models.csv"
    )
