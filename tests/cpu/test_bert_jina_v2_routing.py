# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Jina BERT v2 checkpoints must not be routed to the stock-BERT adapter.

``jinaai/jina-embeddings-v2-*`` configs declare ``model_type: "bert"`` but
describe ALiBi attention and a GLU MLP implemented only by their ``auto_map``
remote code. Stock ``BertModel`` loads them with randomly initialized weights,
so ``hf_bert`` rejects them at adapter resolution.
"""

from typing import Any
from unittest.mock import Mock

import pytest
import torch
from transformers import BertConfig

from hf_adapters import auto_spyre_model, hf_bert
from hf_adapters._adapter_registry import resolve_adapter_for_config
from hf_adapters.auto_spyre_model import (
    TOKEN_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING,
)
from hf_adapters.hf_common import SpyreUnsupportedModelError

# The architecture-relevant fields of jinaai/jina-embeddings-v2-small-en's
# config.json (2026-12-23). base-code / base-zh / base-es additionally carry
# ``attn_implementation: "torch"``; German_Semantic_V3 uses
# ``feed_forward_type: "original"`` with ALiBi.
JINA_V2_SMALL_EN_CONFIG: dict[str, Any] = {
    "model_type": "bert",
    "architectures": ["JinaBertForMaskedLM"],
    "auto_map": {
        "AutoConfig": "jinaai/jina-bert-implementation--configuration_bert.JinaBertConfig",
        "AutoModel": "jinaai/jina-bert-implementation--modeling_bert.JinaBertModel",
    },
    "position_embedding_type": "alibi",
    "feed_forward_type": "geglu",
    "emb_pooler": "mean",
    "hidden_size": 512,
    "intermediate_size": 2048,
    "num_attention_heads": 8,
    "num_hidden_layers": 4,
    "max_position_embeddings": 8192,
    "vocab_size": 30528,
}


def _jina_v2_config(**overrides: Any) -> BertConfig:
    config_dict: dict[str, Any] = {**JINA_V2_SMALL_EN_CONFIG, **overrides}
    return BertConfig.from_dict(config_dict)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"attn_implementation": "torch"},
        {"feed_forward_type": "original", "architectures": ["JinaBertModel"]},
    ],
    ids=["v2-en", "v2-code-zh-es", "german-semantic-v3"],
)
def test_jina_v2_config_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(SpyreUnsupportedModelError, match="alibi"):
        resolve_adapter_for_config(_jina_v2_config(**overrides))


def test_jina_v2_config_is_rejected_for_token_classification() -> None:
    with pytest.raises(SpyreUnsupportedModelError, match="alibi"):
        resolve_adapter_for_config(
            _jina_v2_config(),
            TOKEN_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING,
        )


@pytest.mark.parametrize("position_embedding_type", [None, "absolute"])
def test_stock_bert_config_still_routes_to_hf_bert(
    position_embedding_type: str | None,
) -> None:
    config: BertConfig = BertConfig(hidden_size=768, num_attention_heads=12)
    if position_embedding_type is not None:
        config.position_embedding_type = position_embedding_type
    assert resolve_adapter_for_config(config) is hf_bert


def test_jina_v2_fails_before_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        auto_spyre_model, "_load_model_config", Mock(return_value=_jina_v2_config())
    )
    load: Mock = Mock(
        side_effect=AssertionError("Unsupported checkpoint reached HF loading")
    )
    monkeypatch.setattr(auto_spyre_model, "load_model_common", load)
    with pytest.raises(SpyreUnsupportedModelError):
        auto_spyre_model.AutoSpyreModel.from_pretrained(
            "jinaai/jina-embeddings-v2-small-en", dtype=torch.float16
        )
    load.assert_not_called()
