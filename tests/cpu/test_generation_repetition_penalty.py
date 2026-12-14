import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hf_adapters import hf_common


@pytest.mark.parametrize(
    ("overrides", "expected_tokens"),
    [
        ({}, [[0, 2], [1, 2]]),
        ({"repetition_penalty": 1.1, "do_sample": True, "top_k": 1}, [[0, 2], [1, 2]]),
        ({"repetition_penalty": 1.0}, [[1, 1], [1, 1]]),
        ({"repetition_penalty": None}, [[1, 1], [1, 1]]),
    ],
)
@torch.no_grad()
def test_repetition_penalty_matches_hf(overrides, expected_tokens):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=6,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            pad_token_id=5,
            eos_token_id=None,
        )
    ).eval()
    model.generation_config.repetition_penalty = 1.05
    prompt = torch.tensor([[5, 1, 3, 1], [5, 5, 0, 4]])
    logits = torch.tensor([9.9, 10.0, 9.8, -4.0, -3.0, 7.0])
    options = dict(
        attention_mask=torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
        max_new_tokens=2,
        return_dict_in_generate=True,
        output_logits=True,
        output_scores=True,
        **overrides,
    )
    with model.lm_head.register_forward_hook(
        lambda module, args, output: logits.expand_as(output)
    ):
        expected = model.generate(prompt, **options)

    def fixed_forward(model, input_ids, *args, **kwargs):
        return logits.expand(*input_ids.shape, -1)

    actual = hf_common.generate(fixed_forward, model, prompt.int(), **options)
    assert expected.sequences[:, prompt.shape[1] :].tolist() == expected_tokens
    torch.testing.assert_close(actual.sequences, expected.sequences)
    for step in range(2):
        torch.testing.assert_close(actual.logits[step], expected.logits[step])
        torch.testing.assert_close(actual.scores[step], expected.scores[step])
