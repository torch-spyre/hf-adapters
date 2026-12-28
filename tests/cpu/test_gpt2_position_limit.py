# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from hf_adapters import hf_common, hf_gpt2


@pytest.fixture
def generate(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    config = GPT2Config(
        n_positions=4,
        n_layer=1,
        n_head=1,
        n_embd=16,
        vocab_size=16,
        activation_function="relu",
        pad_token_id=0,
        eos_token_id=2,
    )
    model = GPT2LMHeadModel(config).eval()
    # With identity token embeddings and zero residual updates, greedy decoding
    # repeats the final prompt token. This lets each row reach EOS on demand.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.transformer.wte.weight.copy_(torch.eye(config.vocab_size))
        model.transformer.ln_f.weight.fill_(1)
    hf_gpt2.prepare_for_spyre(model)

    @torch.no_grad()
    def run(ids, **kwargs):
        return hf_common.generate(
            hf_gpt2._run_forward,
            model,
            torch.tensor(ids),
            prefill_backbone_fn=hf_gpt2._run_backbone_forward,
            **kwargs,
        )

    return run


def test_overlong_prompt_rejected_before_prefill(generate):
    with pytest.raises(ValueError, match="prompt has 5 tokens.*only 4 rows"):
        generate([[3] * 5], max_new_tokens=1)


def test_full_prompt_can_predict_one_token_but_cannot_decode_it(generate):
    prompt = [[3] * 4]
    assert generate(prompt, max_new_tokens=1).tolist() == [[3] * 5]
    with pytest.raises(ValueError, match="cannot decode position 4"):
        generate(prompt, max_new_tokens=2)


def test_finished_row_at_limit_does_not_block_shorter_row(generate):
    result = generate(
        [[2, 2, 2, 2, 0], [3, 3, 0, 0, 0]],
        attention_mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]]),
        max_new_tokens=3,
    )
    assert result[:, 5:].tolist() == [[2, 0, 0], [3, 3, 3]]
