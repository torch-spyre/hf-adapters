"""Live-weight embedding and Markov-head semantics shared by the drafters."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._dspark_common import embed_noise_block, markov_bias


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
