"""Exercise native SDPA with transposed projections in prepared encoders."""

import pytest
import torch
from transformers import (
    AutoModel,
    BertConfig,
    DistilBertConfig,
    PreTrainedConfig,
    XLMRobertaConfig,
)

from hf_adapters import hf_bert, hf_distilbert, hf_xlm_roberta
from hf_adapters.hf_common import move_model_to_spyre, prefill_encoder

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("family", ("bert", "xlmr", "distilbert"))
@pytest.mark.parametrize("dtype,batch_size", ((torch.float16, 1), (torch.bfloat16, 2)))
@torch.inference_mode()
def test_encoder_sdpa_views(family: str, dtype: torch.dtype, batch_size: int) -> None:
    torch.random.default_generator.manual_seed(426)
    settings = dict(vocab_size=256, max_position_embeddings=192)
    shared = dict(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
        **settings,
    )
    config: PreTrainedConfig
    if family == "bert":
        config = BertConfig(**shared)
        adapter = hf_bert
    elif family == "xlmr":
        config = XLMRobertaConfig(**shared)
        adapter = hf_xlm_roberta
    else:
        config = DistilBertConfig(
            dim=128, n_layers=2, n_heads=2, hidden_dim=256, **settings
        )
        adapter = hf_distilbert

    model = AutoModel.from_config(config).eval()
    input_ids = torch.randint(3, config.vocab_size, (batch_size, 70))
    mask = torch.ones_like(input_ids)
    mask[-1, -5:] = 0
    input_ids[-1, -5:] = config.pad_token_id
    expected: torch.Tensor = model(input_ids, attention_mask=mask).last_hidden_state
    move_model_to_spyre(model=model, module=adapter, dtype=dtype)
    actual = prefill_encoder(
        adapter._run_backbone_forward, model, input_ids, mask
    ).cpu()
    valid = mask.bool()
    cosines = torch.nn.functional.cosine_similarity(
        actual[valid].float(), expected[valid].float()
    )
    assert (cosines > 0.99).all().item()
