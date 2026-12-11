# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""The embedding adapters must reject explicit caches forwarded by Transformers."""

import pytest
import torch
from transformers import DynamicCache, Qwen3VLModel

from hf_adapters import hf_mistral3_embed, hf_qwen3_vl_embedding
from hf_adapters.hf_common import SpyreUnsupportedFeatureError
from tests.cpu.test_mistral3_embed import _model
from tests.cpu.test_qwen3_vl_embedding import _config, _eager


@pytest.mark.parametrize("family", ["nemotron", "qwen"])
@pytest.mark.parametrize("cache_keyword", ["cache", "past_key_values"])
@torch.inference_mode()
def test_explicit_cache_is_rejected(
    monkeypatch: pytest.MonkeyPatch, family: str, cache_keyword: str
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    if family == "nemotron":
        model = _model()
        hf_mistral3_embed.prepare_for_spyre(model)
    else:
        model = Qwen3VLModel(_config()).eval()
        hf_qwen3_vl_embedding.prepare_for_spyre(model)
    cache = DynamicCache(config=model.language_model.config)
    with pytest.raises(SpyreUnsupportedFeatureError, match="cach"):
        model(
            input_ids=torch.tensor([[3, 7]]), use_cache=False, **{cache_keyword: cache}
        )
