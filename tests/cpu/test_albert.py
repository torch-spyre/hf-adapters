"""ALBERT parity with stock HF, without downloading checkpoints."""

from collections.abc import Callable

import pytest
import torch
from transformers import AlbertConfig, AlbertForMaskedLM, AlbertModel

from hf_adapters import hf_albert, hf_common
from hf_adapters.auto_spyre_model import CONFIG_TO_ADAPTER_MODULE_MAPPING
from hf_adapters.execution import ExternalRuntime


def _config(**overrides: int | bool) -> AlbertConfig:
    config: dict[str, int | bool] = {
        "vocab_size": 97,
        "embedding_size": 32,
        "hidden_size": 128,
        "num_attention_heads": 2,
        "intermediate_size": 192,
        "num_hidden_layers": 4,
    }
    config.update(overrides)
    return AlbertConfig(**config)


@pytest.mark.parametrize("groups,inner_layers", [(1, 1), (2, 2), (4, 1)])
@torch.inference_mode()
def test_dense_prefill_matches_stock(
    groups: int, inner_layers: int, force_eager: None
) -> None:
    config = _config(num_hidden_groups=groups, inner_group_num=inner_layers)
    model = AlbertModel(config).eval()
    input_ids = torch.tensor([[1, 7, 9, 2], [1, 6, 2, 0]])
    attention_mask = input_ids.ne(0)
    token_type_ids = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]])
    expected: torch.Tensor = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
    ).last_hidden_state

    assert CONFIG_TO_ADAPTER_MODULE_MAPPING[type(config)] is hf_albert
    hf_albert.prepare_for_spyre(model)
    blocks: list[Callable[..., torch.Tensor]] = getattr(model, "_spyre_compiled_blocks")
    assert len(blocks) == config.num_hidden_layers * inner_layers
    assert len(set(blocks)) == groups * inner_layers
    actual = hf_common.prefill_encoder(
        hf_albert._run_backbone_forward,
        model,
        input_ids,
        attention_mask,
        token_type_ids,
    )
    torch.testing.assert_close(actual[attention_mask], expected[attention_mask])


def test_external_attention_registration_follows_logical_depth() -> None:
    model = AlbertModel(_config(num_hidden_groups=1, inner_group_num=2)).eval()
    runtime = ExternalRuntime(max_model_len=64, task="embed", is_causal=False)
    hf_albert.prepare_for_spyre(model, runtime=runtime)

    assert [attention.spec.layer_idx for attention in runtime.attentions] == list(
        range(8)
    )


@pytest.mark.parametrize("tied_weights", [False, True])
@torch.inference_mode()
def test_masked_lm_matches_stock(tied_weights: bool, force_eager: None) -> None:
    model = AlbertForMaskedLM(
        _config(num_hidden_groups=4, tie_word_embeddings=tied_weights)
    ).eval()
    input_ids = torch.tensor([[1, 7, 9, 2], [1, 6, 2, 0]])
    attention_mask = input_ids.ne(0)
    expected: torch.Tensor = model(
        input_ids=input_ids, attention_mask=attention_mask
    ).logits
    original_weight = model.get_output_embeddings().weight

    hf_albert.prepare_for_spyre(model)
    assert getattr(model, "_spyre_cpu_submodules") == ("predictions",)
    assert (
        model.get_output_embeddings().weight is not model.get_input_embeddings().weight
    )
    assert (model.get_output_embeddings().weight is original_weight) != tied_weights
    actual = hf_common.prefill_masked_lm(
        hf_albert._run_backbone_forward, model, input_ids, attention_mask
    )
    torch.testing.assert_close(actual[attention_mask], expected[attention_mask])
