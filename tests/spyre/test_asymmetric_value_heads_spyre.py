"""Check native asymmetric attention through prefill and repeated decode."""

from types import ModuleType

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GraniteConfig,
    GraniteMoeHybridConfig,
    Lfm2Config,
    LlamaConfig,
    PretrainedConfig,
)

from hf_adapters import hf_granite, hf_granitemoehybrid, hf_lfm2, hf_llama
from hf_adapters.hf_common import allocate_kv_caches, move_model_to_spyre
from tests.spyre.test_e2e_token_compare_spyre import (
    adapter_greedy_steps,
    hf_greedy_steps,
)

pytestmark = pytest.mark.filterwarnings(
    "error::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.mark.parametrize("family", ["granite", "llama", "granite_micro", "lfm2"])
@torch.inference_mode()
def test_native_asymmetric_value_heads(family: str) -> None:
    torch.manual_seed(29)
    config_kwargs = dict(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    config: PretrainedConfig
    adapter: ModuleType
    if family == "granite":
        config, adapter = GraniteConfig(**config_kwargs), hf_granite
    elif family == "llama":
        config, adapter = LlamaConfig(**config_kwargs), hf_llama
    elif family == "granite_micro":
        config = GraniteMoeHybridConfig(
            **config_kwargs,
            layer_types=["full_attention"] * 2,
            position_embedding_type="rope",
            shared_intermediate_size=256,
            num_local_experts=0,
        )
        adapter = hf_granitemoehybrid
    else:
        config, adapter = Lfm2Config(**config_kwargs, full_attn_idxs=[1]), hf_lfm2

    model = AutoModelForCausalLM.from_config(config).eval()
    tokens = torch.tensor([[1, 3, 5, 7, 9, 11]])
    expected = hf_greedy_steps(model, tokens, num_decode=2)
    model.to(dtype=torch.bfloat16)
    move_model_to_spyre(model, adapter, torch.bfloat16)
    keys, values = allocate_kv_caches(model, 1, 128, torch.bfloat16)
    assert keys[-1].shape == (1, 2, 128, 128)
    assert values[-1].shape == (1, 2, 128, 64)
    assert values[-1].nbytes * 2 == keys[-1].nbytes

    actual = adapter_greedy_steps(adapter._run_forward, model, tokens, num_decode=2)
    for reference, result in zip(expected, actual, strict=True):
        assert reference["token"] == result["token"]
        cosine = torch.nn.functional.cosine_similarity(
            reference["logits"], result["logits"], dim=-1
        )
        assert cosine.item() >= 0.99
