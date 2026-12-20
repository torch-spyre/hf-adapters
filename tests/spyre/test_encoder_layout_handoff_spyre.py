"""Exercise dense encoder layout handoff through an on-device task head."""

import pytest
import torch
from transformers import (
    BertConfig,
    BertForTokenClassification,
    XLMRobertaConfig,
    XLMRobertaForTokenClassification,
)

from hf_adapters import hf_bert, hf_xlm_roberta
from hf_adapters.hf_common import move_model_to_spyre, prefill_token_classification

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("xlmr", (False, True), ids=("bert", "xlmr"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("batch_size", (1, 2))
@torch.inference_mode()
def test_encoder_layout_handoff(
    xlmr: bool, dtype: torch.dtype, batch_size: int
) -> None:
    torch.manual_seed(728)
    config_options = dict(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=256,
        max_position_embeddings=192,
        num_labels=19,
    )
    model: BertForTokenClassification | XLMRobertaForTokenClassification
    if xlmr:
        model = XLMRobertaForTokenClassification(
            XLMRobertaConfig(type_vocab_size=1, **config_options)
        )
        adapter = hf_xlm_roberta
    else:
        model = BertForTokenClassification(
            BertConfig(type_vocab_size=2, **config_options)
        )
        adapter = hf_bert
    model.eval()
    input_ids = torch.randint(3, config_options["vocab_size"], (batch_size, 70))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[-1, -5:] = 0
    input_ids[-1, -5:] = model.config.pad_token_id
    expected = model(input_ids, attention_mask=attention_mask).logits

    move_model_to_spyre(model=model, module=adapter, dtype=dtype)
    assert model.classifier.weight.device.type == "spyre"
    actual = prefill_token_classification(
        adapter._run_backbone_forward, model, input_ids, attention_mask
    )
    valid = attention_mask.bool()
    torch.testing.assert_close(
        actual[valid].float(), expected[valid].float(), rtol=0.02, atol=0.01
    )
