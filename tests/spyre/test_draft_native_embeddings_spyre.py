"""Native drafter embedding lookup, live weights and downstream Markov matmul."""

import warnings
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hf_adapters._dspark_common import embed_noise_block, markov_bias


@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_native_noise_embedding(dtype: torch.dtype, compiled: bool) -> None:
    import torch_spyre  # noqa: F401

    torch.manual_seed(921)
    for width, shape, multiplier in (
        (128, (2, 7), 2.0),
        (2560, (1, 16), 1.0),
        (2816, (2, 64), 1.0),
    ):
        weights = torch.randint(-16, 17, (1024, width)).to(dtype) / 16
        ids = torch.randint(0, 1024, shape)
        expected = F.embedding(ids, weights) * multiplier
        model = SimpleNamespace(
            embed_tokens=nn.Embedding.from_pretrained(weights, freeze=True).to("spyre"),
            embedding_multiplier=multiplier,
        )

        def lookup(tokens: torch.Tensor) -> torch.Tensor:
            return embed_noise_block(model, tokens)

        execute: Callable[[torch.Tensor], torch.Tensor] = (
            torch.compile(lookup, dynamic=False) if compiled else lookup
        )
        actual = execute(ids)
        assert actual.device.type == "spyre"
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        model.embed_tokens.weight = nn.Parameter(
            (weights + 1).to("spyre"), requires_grad=False
        )
        torch.testing.assert_close(
            execute(ids).cpu(),
            F.embedding(ids, weights + 1) * multiplier,
            rtol=0,
            atol=0,
        )


def _large_vocab_weights(vocab_size: int, dtype: torch.dtype) -> torch.Tensor:
    """Exactly representable, unique row signatures expose misindexed tokens."""
    rows: torch.Tensor = torch.arange(vocab_size)
    weights: torch.Tensor = torch.empty(vocab_size, 128, dtype=dtype)
    for bit in range(18):
        weights[:, bit::18] = ((rows >> bit) & 1).to(dtype)[:, None]
    return weights


@pytest.mark.filterwarnings("error::torch_spyre.ops.fallbacks.FallbackWarning")
@pytest.mark.parametrize("vocab_size", [151936, 262144], ids=["qwen3", "gemma4"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("one_dimensional", [False, True], ids=["noise", "markov-prev"])
@torch.no_grad()
def test_native_large_vocab_embedding(
    vocab_size: int, dtype: torch.dtype, compiled: bool, one_dimensional: bool
) -> None:
    import torch_spyre  # noqa: F401

    weights: torch.Tensor = _large_vocab_weights(vocab_size, dtype)
    # Include integer-precision boundaries and adjacent rows at the vocabulary
    # end. The 1D case has the same shape as a batch of Markov previous IDs.
    ids: torch.Tensor = torch.tensor(
        [
            0,
            2047,
            2048,
            2049,
            65535,
            65536,
            65537,
            131071,
            131072,
            vocab_size - 3,
            vocab_size - 2,
            vocab_size - 1,
        ]
    )
    if not one_dimensional:
        ids = ids.reshape(2, 6)
    weight: torch.Tensor = weights.to("spyre")

    def lookup(tokens: torch.Tensor) -> torch.Tensor:
        return F.embedding(tokens.to(weight.device), weight)

    execute: Callable[[torch.Tensor], torch.Tensor] = (
        torch.compile(lookup, dynamic=False) if compiled else lookup
    )
    actual: torch.Tensor = execute(ids)
    assert actual.device.type == "spyre"
    torch.testing.assert_close(actual.cpu(), F.embedding(ids, weights), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_host_noise_embedding_returns_spyre(dtype: torch.dtype) -> None:
    import torch_spyre  # noqa: F401

    weights = torch.arange(1024 * 128).reshape(1024, 128).remainder(17).to(dtype) / 16
    model = SimpleNamespace(
        embed_tokens=nn.Embedding.from_pretrained(weights, freeze=True),
        embedding_multiplier=2.0,
    )
    ids = torch.tensor([[0, 7, 731]])
    for tokens in (ids, ids.to("spyre")):
        actual = embed_noise_block(model, tokens)
        assert model.embed_tokens.weight.device.type == "cpu"
        assert actual.device.type == "spyre"
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.cpu(), F.embedding(ids, weights) * 2, rtol=0, atol=0
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_native_markov_embedding_and_projection(dtype: torch.dtype) -> None:
    import torch_spyre  # noqa: F401
    from torch_spyre.ops.fallbacks import FallbackWarning

    torch.manual_seed(922)
    embedding = nn.Embedding(1024, 128, dtype=dtype)
    projection = nn.Linear(128, 128, bias=False, dtype=dtype)
    ids = torch.tensor([0, 731])
    expected = projection(embedding(ids))[..., :123]
    model = SimpleNamespace(
        markov_head=SimpleNamespace(
            markov_w1=embedding.to("spyre"),
            markov_w2=projection.to("spyre"),
            _spyre_real_vocab=123,
        )
    )
    # Reject fallback for lookup alone; the downstream projection is independent.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FallbackWarning)
        latent: torch.Tensor = F.embedding(
            ids.to("spyre"), model.markov_head.markov_w1.weight
        )
    assert latent.device.type == "spyre"
    actual = markov_bias(model, ids)
    assert actual.device.type == "cpu"
    assert actual.shape == (2, 123)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.02)


@pytest.mark.parametrize("vocab_size", [151936, 262144], ids=["qwen3", "gemma4"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_large_vocab_markov_bias(vocab_size: int, dtype: torch.dtype) -> None:
    import torch_spyre  # noqa: F401

    weights: torch.Tensor = _large_vocab_weights(vocab_size, dtype)
    ids: torch.Tensor = torch.tensor([vocab_size - 3, vocab_size - 2, vocab_size - 1])
    # Identity projection preserves the unique lookup signatures through the
    # production helper, without allocating another full-vocabulary readout.
    projection: nn.Linear = nn.Linear(128, 128, bias=False, dtype=dtype)
    projection.weight = nn.Parameter(torch.eye(128, dtype=dtype), requires_grad=False)
    model = SimpleNamespace(
        markov_head=SimpleNamespace(
            markov_w1=nn.Embedding.from_pretrained(weights, freeze=True).to("spyre"),
            markov_w2=projection.to("spyre"),
            _spyre_real_vocab=123,
        )
    )
    actual: torch.Tensor = markov_bias(model, ids)
    assert actual.device.type == "cpu"
    torch.testing.assert_close(
        actual, F.embedding(ids, weights)[..., :123], rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("embedding_device", ["cpu", "spyre"])
@torch.no_grad()
def test_prepared_dspark_block(dtype: torch.dtype, embedding_device: str) -> None:
    pytest.importorskip("deepspec")
    from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel
    from transformers import Qwen3Config

    from hf_adapters import hf_common, hf_dspark_qwen3

    torch.manual_seed(921)
    config = Qwen3Config(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        block_size=7,
        target_layer_ids=[1, 2],
        mask_token_id=4,
        num_anchors=1,
        enable_confidence_head=False,
        markov_rank=0,
        layer_types=["full_attention"] * 2,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3DSparkModel(config).float().eval().requires_grad_(False)
    ids = torch.tensor([[7, 4, 4, 4, 4, 4, 4]])
    context = torch.randn(1, 56, 512)
    positions = torch.arange(63)[None]
    # Independent stock DeepSpec backbone, before preparation. Invalid context
    # rows are masked; all seven noise-block keys are visible to every query.
    allowed = torch.cat((torch.arange(56) < 12, torch.ones(7, dtype=torch.bool)))
    expected = model._forward_backbone(
        position_ids=positions,
        noise_embedding=model.embed_tokens(ids),
        target_hidden_states=context,
        attention_mask=allowed[None, None, None],
    )
    hf_common.move_model_to_spyre(model, hf_dspark_qwen3, dtype)
    assert model.embed_tokens.weight.device.type == "spyre"
    assert not hasattr(model, "_spyre_embed_w_cpu")
    # Integrations may deliberately retain the live token table on the host.
    if embedding_device == "cpu":
        model.embed_tokens.to("cpu")
    frequencies = model._spyre_rope(torch.empty(1, 64, 256), torch.arange(64)[None])
    actual = hf_dspark_qwen3._run_draft_block(model, ids, context, frequencies, 12)
    values = actual.cpu().float()
    assert torch.isfinite(values).all()
    assert F.cosine_similarity(values, expected, dim=-1).min() >= 0.99
    assert actual.device.type == "spyre"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_prepared_xpress_block(dtype: torch.dtype) -> None:
    from hf_adapters import hf_common, hf_xpress_qwen3
    from tests._xpress_reference import reference_block_hidden
    from tests.cpu.test_xpress_cpu import _context, _loaded_drafter

    model = _loaded_drafter(hf_xpress_qwen3)
    model.ctx_pad = 56
    features, positions = _context()
    expected = reference_block_hidden(model, features, positions, 7)
    ids = torch.tensor([[7, 4, 4, 4, 4, 4, 4, 4]])
    hf_common.move_model_to_spyre(model, hf_xpress_qwen3, dtype)
    assert model.embed_tokens.weight.device.type == "cpu"
    assert model.lm_head.weight.device.type == "spyre"
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert model.xpress_head.token_embed.weight.device.type == "cpu"
    assert not hasattr(model, "_spyre_embed_w_cpu")
    embedding = model.get_input_embeddings()
    assert embedding is model.embed_tokens
    # CPU callers use the live host weight without moving IDs or results.
    expected_embedding = F.embedding(ids, embedding.weight.cpu())
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        cpu_embedding: torch.Tensor = embedding(ids)
    assert cpu_embedding.device.type == "cpu"
    assert "aten::_to_copy" not in {event.key for event in profile.key_averages()}
    torch.testing.assert_close(cpu_embedding, expected_embedding, rtol=0, atol=0)
    for tokens in (ids, ids.to("spyre")):
        actual_embedding = embedding(tokens)
        assert actual_embedding.device == tokens.device
        # Spyre stores uploaded rows at device precision independently of lookup.
        expected_on_device: torch.Tensor = expected_embedding.to(tokens.device).cpu()
        torch.testing.assert_close(
            actual_embedding.cpu(), expected_on_device, rtol=0, atol=0
        )
        # Public callers can combine embeddings with tensors on their own device.
        caller_tensor = torch.zeros(
            expected_embedding.shape, dtype=dtype, device=tokens.device
        )
        torch.testing.assert_close(
            (actual_embedding + caller_tensor).cpu(), expected_on_device, rtol=0, atol=0
        )
    actual = hf_xpress_qwen3.run_draft_block(model, features, positions, 7)
    values = actual.cpu().float()
    assert torch.isfinite(values).all()
    assert F.cosine_similarity(values, expected, dim=-1).min() >= 0.99
    replacement = embedding.weight.cpu() + 1
    embedding.weight = nn.Parameter(replacement, requires_grad=False)
    expected_replacement = F.embedding(ids, embedding.weight.cpu())
    assert not torch.equal(expected_replacement, expected_embedding)
    actual_replacement: torch.Tensor = embedding(ids)
    assert actual_replacement.device == ids.device
    torch.testing.assert_close(
        actual_replacement.cpu(), expected_replacement, rtol=0, atol=0
    )
