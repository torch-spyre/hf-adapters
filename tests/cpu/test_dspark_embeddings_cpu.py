"""Live-weight embedding and Markov-head semantics shared by the drafters."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._dspark_common import (
    _pad_markov_w2,
    embed_noise_block,
    install_spyre_markov,
    markov_bias,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("multiplier", [1.0, 2.0])
def test_noise_embedding_uses_live_weight(
    dtype: torch.dtype, multiplier: float
) -> None:
    weights = torch.arange(37 * 128).reshape(37, 128).remainder(17).to(dtype) / 16
    model = SimpleNamespace(
        embed_tokens=nn.Embedding.from_pretrained(weights, freeze=True),
        embedding_multiplier=multiplier,
    )
    ids = torch.tensor([[1, 5, 36], [20, 0, 3]])
    torch.testing.assert_close(
        embed_noise_block(model, ids), F.embedding(ids, weights) * multiplier
    )
    replacement = weights + 1
    model.embed_tokens.weight = nn.Parameter(replacement, requires_grad=False)
    torch.testing.assert_close(
        embed_noise_block(model, ids), F.embedding(ids, replacement) * multiplier
    )
    model.embed_tokens.to(dtype=torch.float32)
    actual = embed_noise_block(model, ids)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual, F.embedding(ids, replacement.float()) * multiplier
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_markov_bias_uses_live_embedding_and_real_vocab(dtype: torch.dtype) -> None:
    torch.manual_seed(921)
    embedding = nn.Embedding(37, 128, dtype=dtype)
    projection = nn.Linear(128, 64, bias=False, dtype=dtype)
    model = SimpleNamespace(
        markov_head=SimpleNamespace(
            markov_w1=embedding, markov_w2=projection, _spyre_real_vocab=37
        )
    )
    ids = torch.tensor([1, 36])
    expected = F.linear(F.embedding(ids, embedding.weight), projection.weight)[..., :37]
    torch.testing.assert_close(markov_bias(model, ids), expected)
    embedding.weight = nn.Parameter(embedding.weight.detach() + 1, requires_grad=False)
    expected = F.linear(F.embedding(ids, embedding.weight), projection.weight)[..., :37]
    actual = markov_bias(model, ids)
    assert actual.device.type == "cpu"
    assert actual.shape == (2, 37)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("head_kind", ["missing", "none", "no_w2"])
def test_markov_setup_skips_unsupported_head(
    head_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Skipping a head must not import optional DeepSpec sampling either.
    monkeypatch.setitem(sys.modules, "deepspec.utils.sampling", None)
    model = SimpleNamespace()
    original_sampler = object()
    if head_kind == "none":
        model.markov_head = None
    elif head_kind == "no_w2":
        model.markov_head = SimpleNamespace(sample_block_tokens=original_sampler)

    _pad_markov_w2(model)
    install_spyre_markov(model)
    if head_kind == "no_w2":
        assert model.markov_head.sample_block_tokens is original_sampler
        assert not hasattr(model.markov_head, "_spyre_real_vocab")
    with pytest.raises(ValueError, match="Markov head with markov_w2"):
        markov_bias(model, torch.tensor([1]))


@torch.no_grad()
def test_installed_markov_sampler_matches_sequential_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sample_tokens(logits: torch.Tensor, *, temperature: float) -> torch.Tensor:
        assert temperature == 0.0
        return logits.argmax(dim=-1)

    sampling = ModuleType("deepspec.utils.sampling")
    sampling.sample_tokens = sample_tokens
    monkeypatch.setitem(sys.modules, sampling.__name__, sampling)
    torch.manual_seed(921)
    embedding = nn.Embedding(37, 128)
    projection = nn.Linear(128, 37, bias=False)
    model = SimpleNamespace(
        markov_head=SimpleNamespace(markov_w1=embedding, markov_w2=projection)
    )
    logits = torch.randn(2, 3, 37)
    previous = torch.tensor([1, 36])
    expected_logits = torch.empty_like(logits)
    expected_tokens = torch.empty(2, 3, dtype=torch.long)
    for step in range(3):
        corrected = logits[:, step] + projection(embedding(previous))
        previous = corrected.argmax(dim=-1)
        expected_logits[:, step] = corrected
        expected_tokens[:, step] = previous

    _pad_markov_w2(model)
    install_spyre_markov(model)
    assert model.markov_head.markov_w2.weight.shape == (64, 128)
    actual_tokens, actual_logits = model.markov_head.sample_block_tokens(
        logits,
        first_prev_token_ids=torch.tensor([1, 36]),
        hidden_states=torch.zeros(2, 3, 128),
    )
    torch.testing.assert_close(actual_tokens, expected_tokens)
    torch.testing.assert_close(actual_logits, expected_logits)
