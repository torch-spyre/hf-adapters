# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 hybrid state and numerical parity against stock Transformers."""

import copy
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLVideoProcessor,
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
)
from transformers.masking_utils import build_selection_mask

import tests.conftest  # noqa: F401, E402
from hf_adapters import _qwen_commons, hf_common, hf_qwen4_moe, hf_qwen4_vision_mm
from hf_adapters.auto_spyre_model import (
    AutoSpyreModelForCausalLM,
    resolve_adapter_module,
)
from hf_adapters.spyre_tensor_parallel import SPYRE_CPU_REPLICATED, SPYRE_MOE_EXPERTS
from tests._qwen_hybrid_helpers import qwen4_config, qwen4_model, run_qwen4_chunks
from tests._tokenizer_helpers import load_tokenizer_common
from tests.cpu.conftest import _unwrap_compiled_blocks


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


@pytest.mark.parametrize("budget", [8, 9, 12])
@torch.no_grad()
def test_dense_selection_matches_stock_indexer(budget: int) -> None:
    """Complete groups, unfinished tails and padding select the same physical keys."""
    model = qwen4_model(indexer_budget=budget)
    hidden: torch.Tensor = torch.randn(2, budget, model.config.hidden_size)
    validity: torch.Tensor = torch.ones(2, budget, dtype=torch.bool)
    validity[0, :2] = False
    validity[1, :3] = False
    validity[1, 5] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    compression_mask: torch.Tensor = torch.nn.functional.pad(
        validity.long().cumsum(1), (1, 0)
    )
    native_cache = DynamicCache(config=model.config)
    topk: torch.Tensor = model.model.layers[1].self_attn.indexer(
        hidden,
        model.model.rotary_emb(hidden, positions),
        compression_mask,
        cache=native_cache,
    )
    capacity: int = budget + 4
    auxiliary = hf_qwen4_moe.Qwen4AuxiliaryCache(
        native_cache, torch.nn.functional.pad(validity, (0, 4))
    )
    actual: torch.Tensor = hf_qwen4_moe._dense_attention_selection(
        auxiliary, torch.arange(budget), validity, capacity
    )
    expected: torch.Tensor = build_selection_mask(topk, capacity).unsqueeze(1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("budget_offset", [-1, 0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_dense_attention_capacity_boundary_matches_stock(
    monkeypatch: pytest.MonkeyPatch, budget_offset: int, dtype: torch.dtype
) -> None:
    """Only bounded requests skip the indexer, preserving native chunk/decode logits."""
    monkeypatch.setattr(torch, "compile", _eager)
    chunks: list[int] = [9, 55, 1, 1, 1, 1, 1]
    capacity: int = hf_common.generation_cache_len(sum(chunks), 1)
    reference = qwen4_model(dtype, indexer_budget=capacity + budget_offset)
    adapted = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2, sum(chunks)))
    ids[:, 8] = 2
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    validity[0, :3] = False
    validity[1, :5] = False
    validity[1, 35] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_qwen4_moe.prepare_for_spyre(adapted)
    hf_common.set_rope_dtype(adapted, dtype)
    indexer: Any = adapted.model.layers[1].self_attn.indexer
    original: Callable[..., torch.Tensor] = indexer.forward
    calls: list[int] = []

    def record_indexer(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer, "forward", record_indexer)
    actual, keys, _ = run_qwen4_chunks(adapted, ids, validity, chunks)
    tolerance: float = 3e-4 if dtype == torch.float32 else 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        actual[validity], expected[validity], atol=tolerance, rtol=tolerance
    )
    auxiliary = keys[-1]
    assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
    assert auxiliary.use_dense_attention == (budget_offset >= 0)
    assert len(calls) == (0 if budget_offset >= 0 else len(chunks))
    assert (auxiliary.cache.get_compression_tail(1) is None) == (budget_offset >= 0)


@torch.no_grad()
def test_dense_attention_decision_is_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short request, a longer sparse request and a repeated request stay independent."""
    monkeypatch.setattr(torch, "compile", _eager)
    budget: int = hf_common.generation_cache_len(8, 1)
    adapted = qwen4_model(indexer_budget=budget)
    adapted.config.max_position_embeddings = 1024
    reference = copy.deepcopy(adapted)
    hf_qwen4_moe.prepare_for_spyre(adapted)
    hf_common.set_rope_dtype(adapted, torch.float32)
    short_ids: torch.Tensor = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
    long_ids: torch.Tensor = torch.randint(3, 128, (1, 517))
    first: torch.Tensor | None = None
    for ids, chunks, dense in (
        (short_ids, [5, 1, 1, 1], True),
        (long_ids, [64] * 8 + [1, 1, 1, 1, 1], False),
        (short_ids, [5, 1, 1, 1], True),
    ):
        expected: torch.Tensor = reference(ids, use_cache=False).logits
        actual, keys, _ = run_qwen4_chunks(
            adapted, ids, torch.ones_like(ids, dtype=torch.bool), chunks
        )
        torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)
        auxiliary = keys[-1]
        assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
        assert auxiliary.use_dense_attention == dense
        if dense:
            if first is None:
                first = actual
            else:
                torch.testing.assert_close(actual, first, atol=0, rtol=0)


@pytest.mark.parametrize("chunks", [[64, 64, 1, 1, 1], [5, 59, 64, 1, 1, 1]])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("native_cpu", [False, True])
@torch.no_grad()
def test_chunked_prefill_decode_matches_stock(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[int],
    padded: bool,
    native_cpu: bool,
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    reference = qwen4_model()
    adapted = copy.deepcopy(reference)
    length = sum(chunks)
    ids = torch.randint(3, reference.config.vocab_size, (2 if padded else 1, length))
    # EOS resets hashed history within a request, including at a chunk boundary.
    eos = reference.config.eos_token_id
    assert isinstance(eos, int)
    ids[:, 63] = eos
    validity = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
        validity[1, 66] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    native_cache = DynamicCache(config=reference.config)
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        cache=native_cache,
        use_cache=True,
    ).logits
    hf_qwen4_moe.prepare_for_spyre(adapted, use_native_cpu=native_cpu)
    hf_common.set_rope_dtype(adapted, torch.float32)
    actual, keys, values = run_qwen4_chunks(adapted, ids, validity, chunks)
    torch.testing.assert_close(
        actual[validity], expected[validity], atol=3e-4, rtol=3e-4
    )
    assert torch.isfinite(actual).all()
    auxiliary = keys[-1]
    assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
    assert auxiliary is values[-1]
    assert auxiliary.cache.get_conv_state(0, state_idx=1) is not None
    assert auxiliary.cache.get_conv_state(0, state_idx=2) is not None
    assert auxiliary.cache.get_compression_tail(1) is not None
    native_conv = native_cache.get_conv_state(0)
    native_recurrent = native_cache.get_recurrent_state(0)
    assert native_conv is not None and native_recurrent is not None
    conv = keys[0]
    recurrent = values[0]
    assert isinstance(conv, torch.Tensor) and isinstance(recurrent, torch.Tensor)
    torch.testing.assert_close(
        conv, native_conv[..., -3:].transpose(1, 2), atol=3e-4, rtol=3e-4
    )
    packed = recurrent.view(
        2, ids.shape[0], reference.config.linear_num_value_heads, 128, 128
    )
    torch.testing.assert_close(
        _qwen_commons.join_hilo(packed[0], packed[1]).transpose(-1, -2),
        native_recurrent,
        atol=3e-4,
        rtol=3e-4,
    )
    torch.testing.assert_close(
        auxiliary.cache.get_conv_state(0, state_idx=2),
        native_cache.get_conv_state(0, state_idx=2),
    )
    torch.testing.assert_close(
        auxiliary.cache.get_conv_state(0, state_idx=1),
        native_cache.get_conv_state(0, state_idx=1),
        atol=3e-4,
        rtol=3e-4,
    )
    torch.testing.assert_close(
        auxiliary.cache.get_compression_tail(1),
        native_cache.get_compression_tail(1),
        atol=3e-4,
        rtol=3e-4,
    )
    # A fresh allocation and a repeated request must start from clean state.
    repeated, fresh_keys, _ = run_qwen4_chunks(adapted, ids, validity, chunks)
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)
    assert fresh_keys[-1] is not auxiliary


@torch.no_grad()
def test_shared_cpu_fixture_unwraps_qwen4_stages() -> None:
    reference = qwen4_model()
    adapted = copy.deepcopy(reference)
    ids = torch.tensor([[4, 5, 6, 7, 8]])
    expected = reference(ids, use_cache=False).logits
    hf_qwen4_moe.prepare_for_spyre(adapted)
    hf_common.set_rope_dtype(adapted, torch.float32)
    _unwrap_compiled_blocks(adapted)
    actual, _, _ = run_qwen4_chunks(
        adapted, ids, torch.ones_like(ids, dtype=torch.bool), [4, 1]
    )
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("native_cpu", [False, True])
@torch.no_grad()
def test_reduced_precision_hybrid_matches_stock(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, native_cpu: bool
) -> None:
    """Sparse selection must retain native convolution and gated-norm rounding."""
    monkeypatch.setattr(torch, "compile", _eager)
    reference = qwen4_model(dtype)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, reference.config.vocab_size, (2, 131))
    validity = torch.ones_like(ids, dtype=torch.bool)
    validity[0, :7] = False
    validity[1, :11] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_qwen4_moe.prepare_for_spyre(adapted, use_native_cpu=native_cpu)
    actual, _, _ = run_qwen4_chunks(adapted, ids, validity, [64, 64, 1, 1, 1])
    # Two dtype ulps accommodate different chunked/recurrent accumulation orders.
    tolerance: float = 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        actual[validity], expected[validity], atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("prepared", [False, True])
@torch.no_grad()
def test_hyper_connections_match_stock(
    monkeypatch: pytest.MonkeyPatch, prepared: bool
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    model = qwen4_model()
    mixer = model.model.layers[0].attn_hyper_connection
    hidden = torch.randn(2, 5, mixer.hc_count * mixer.hidden_size)
    expected, residual, injection = mixer(hidden)
    reducer: torch.nn.Linear | None = None
    expander: torch.nn.Linear | None = None
    if prepared:
        hf_qwen4_moe._prepare_hyper_connections(model, model.model, model.config)
        assert isinstance(model._spyre_hc_reduce, torch.nn.Linear)
        assert isinstance(model._spyre_hc_expand, torch.nn.Linear)
        reducer = model._spyre_hc_reduce
        expander = model._spyre_hc_expand
    actual, actual_injection = hf_qwen4_moe._mix_for_block(
        hidden, mixer, reducer, expander
    )
    torch.testing.assert_close(actual, expected)
    if prepared:
        torch.testing.assert_close(
            actual_injection.unflatten(-1, (mixer.hc_count, hf_common.BLOCK_SIZE)),
            injection.unsqueeze(-1).expand(-1, -1, -1, hf_common.BLOCK_SIZE),
        )
    else:
        torch.testing.assert_close(actual_injection, injection)
    output = torch.randn_like(expected)
    torch.testing.assert_close(
        hf_qwen4_moe._inject_streams(hidden, output, actual_injection),
        residual + (output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2),
    )


def test_loader_dispatch_and_request_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    model = qwen4_model()
    model.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_qwen4_moe
    loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    ids = torch.tensor([[4, 5, 6, 7]])
    first = loaded.generate(
        input_ids=ids, max_new_tokens=3, eos_token_id=None, do_sample=False
    )
    second = loaded.generate(
        input_ids=ids, max_new_tokens=3, eos_token_id=None, do_sample=False
    )
    native = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32, use_kernels=False
    )
    expected = native.generate(
        input_ids=ids, max_new_tokens=3, eos_token_id=None, do_sample=False
    )
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)


def test_tp_plan_keeps_host_auxiliary_modules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = qwen4_model()
    model.save_pretrained(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "2")
    plan, _ = hf_common._resolve_tp_plan(
        tmp_path, AutoModelForCausalLM, "auto", hf_qwen4_moe
    )
    assert plan["model.layers.*.mlp.experts"] == SPYRE_MOE_EXPERTS
    assert (
        plan["model.layers.0.ple.ple_embedding.ngram_embedding"] == SPYRE_CPU_REPLICATED
    )
    assert (
        plan["model.layers.1.self_attn.indexer.index_qk_proj"] == SPYRE_CPU_REPLICATED
    )
    assert plan["model.layers.0.mlp.gate"] == SPYRE_CPU_REPLICATED


def test_tokenizer_layout_and_explicit_subfolder(tmp_path: Path) -> None:
    qwen4_config().save_pretrained(tmp_path)
    for subfolder, token_id in (("tokenizer-compat", 1), ("caller", 2)):
        backend = Tokenizer(
            WordLevel({"[UNK]": 0, "hello": token_id}, unk_token="[UNK]")
        )
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.save_pretrained(tmp_path / subfolder)
    default = load_tokenizer_common(tmp_path)
    explicit = load_tokenizer_common(tmp_path, subfolder="caller")
    assert default.encode("hello") == [1]
    assert explicit.encode("hello") == [2]


def test_tokenizer_from_fresh_offline_hub_cache(tmp_path: Path) -> None:
    revision = "a" * 40
    snapshot = tmp_path / "models--test--qwen4" / "snapshots" / revision
    qwen4_config().save_pretrained(snapshot)
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.save_pretrained(snapshot / "tokenizer-compat")
    # No negative-cache entries for missing tokenizer-compat/config.json:
    # native AutoTokenizer's config discovery fails despite cached tokenizers.
    with pytest.raises(OSError):
        AutoTokenizer.from_pretrained(
            "test/qwen4",
            subfolder="tokenizer-compat",
            cache_dir=tmp_path,
            revision=revision,
            local_files_only=True,
        )
    loaded = load_tokenizer_common(
        "test/qwen4",
        adapter_module=hf_qwen4_moe,
        cache_dir=tmp_path,
        revision=revision,
        local_files_only=True,
    )
    assert loaded.encode("hello") == [1]


@pytest.mark.parametrize("model_subfolder", ["", "model"])
def test_vision_processor_from_fresh_offline_hub_cache(
    tmp_path: Path, model_subfolder: str
) -> None:
    revision = "a" * 40
    model_dir = (
        tmp_path / "models--test--qwen4" / "snapshots" / revision / model_subfolder
    )
    Qwen4MoeConfig(text_config=qwen4_config()).save_pretrained(model_dir)
    Qwen2VLImageProcessor().save_pretrained(model_dir)
    Qwen3VLVideoProcessor().save_pretrained(model_dir)
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.save_pretrained(model_dir / "tokenizer-compat")

    processor = hf_qwen4_vision_mm.load_processor(
        "test/qwen4",
        subfolder=model_subfolder,
        cache_dir=tmp_path,
        revision=revision,
        local_files_only=True,
    )

    assert processor.tokenizer.encode("hello") == [1]


def test_tokenizer_preserves_explicit_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from transformers import AutoConfig

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.save_pretrained(tmp_path / "tokenizer-compat")

    def unexpected_config_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An explicit config must bypass model-config discovery")

    monkeypatch.setattr(AutoConfig, "from_pretrained", unexpected_config_load)
    loaded = load_tokenizer_common(
        tmp_path,
        adapter_module=hf_qwen4_moe,
        config=qwen4_config(),
        local_files_only=True,
    )
    assert loaded.encode("hello") == [1]


def test_loading_preserves_native_rotary_precision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    qwen4_model().save_pretrained(tmp_path)
    reference = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.bfloat16, use_kernels=False
    )
    expected = reference.model.rotary_emb.inv_freq.clone()
    loaded = AutoSpyreModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    torch.testing.assert_close(
        loaded.model.rotary_emb.inv_freq, expected, atol=0, rtol=0
    )


def test_loading_frees_model_by_refcount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.cpu.test_load_cpu import _assert_freed_by_refcount

    monkeypatch.setattr(torch, "compile", _eager)
    qwen4_model().save_pretrained(tmp_path)

    def load() -> Any:
        return AutoSpyreModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)

    _assert_freed_by_refcount(load)


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is required"
)
def test_real_tp_checkpoint_loading(tmp_path: Path) -> None:
    root: Path = Path(__file__).resolve().parents[2]
    env: dict[str, str] = dict(os.environ)
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", PYTHONPATH=str(root))
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).resolve()),
            str(tmp_path),
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(2):
        assert (
            f"Qwen4 TP2 rank {rank}: placement and numerical parity passed"
            in result.stdout
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_low_precision_matches_stock(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    reference = qwen4_model(dtype)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, 128, (1, 18))
    validity = torch.ones_like(ids, dtype=torch.bool)
    expected = reference(ids, use_cache=False).logits
    hf_qwen4_moe.prepare_for_spyre(adapted)
    hf_common.set_rope_dtype(adapted, dtype)
    actual, _, _ = run_qwen4_chunks(adapted, ids, validity, [16, 1, 1])
    cosine = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    assert cosine.min().item() > 0.999
    assert torch.isfinite(actual).all()


def test_composite_checkpoint_loads_text_decoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch, "compile", _eager)
    config = Qwen4MoeConfig(
        text_config=qwen4_config(),
        vision_config={
            "depth": 1,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 16,
        },
    )
    reference = Qwen4MoeForConditionalGeneration(config).eval()
    reference.save_pretrained(tmp_path)
    assert resolve_adapter_module(tmp_path) is hf_qwen4_moe
    loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    ids = torch.tensor([[4, 5, 6, 7]])
    expected = reference.generate(
        input_ids=ids, max_new_tokens=3, eos_token_id=None, do_sample=False
    )
    actual = loaded.generate(
        input_ids=ids, max_new_tokens=3, eos_token_id=None, do_sample=False
    )
    torch.testing.assert_close(actual, expected)
    assert not hasattr(loaded.model, "visual")


@pytest.mark.parametrize("prepared", [False, True])
@torch.no_grad()
def test_hyper_connections_compile_fullgraph(prepared: bool) -> None:
    model = qwen4_model()
    mixer = model.model.layers[0].attn_hyper_connection
    hidden = torch.randn(2, 5, 512)
    expected, _, injection = mixer(hidden)
    reducer: torch.nn.Linear | None = None
    expander: torch.nn.Linear | None = None
    if prepared:
        hf_qwen4_moe._prepare_hyper_connections(model, model.model, model.config)
        assert isinstance(model._spyre_hc_reduce, torch.nn.Linear)
        assert isinstance(model._spyre_hc_expand, torch.nn.Linear)
        reducer = model._spyre_hc_reduce
        expander = model._spyre_hc_expand

    def mix(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return hf_qwen4_moe._mix_for_block(x, mixer, reducer, expander)

    compiled = torch.compile(mix, dynamic=False, fullgraph=True)
    actual, actual_injection = compiled(hidden)
    torch.testing.assert_close(actual, expected)
    block_output = torch.randn_like(expected)
    compiled_injection = torch.compile(
        hf_qwen4_moe._inject_streams, dynamic=False, fullgraph=True
    )
    torch.testing.assert_close(
        compiled_injection(hidden, block_output, actual_injection),
        hidden + (block_output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2),
    )
    if prepared:
        actual_injection = actual_injection.unflatten(
            -1, (mixer.hc_count, hf_common.BLOCK_SIZE)
        )[..., 0]
    torch.testing.assert_close(actual_injection, injection)


@torch.no_grad()
def test_sigmoid_deltanet_compiles_fullgraph() -> None:
    linear = qwen4_model().model.layers[0].linear_attn
    hidden = torch.randn(1, 1, 128)
    expected = linear(hidden)
    constants = _qwen_commons.prepare_gdn_constants(linear, "cpu")
    constants.gate_activation = "sigmoid"
    qkvz = torch.cat((linear.in_proj_qkv(hidden), linear.in_proj_z(hidden)), dim=-1)
    ba = torch.nn.functional.linear(
        hidden,
        _qwen_commons.pad_ba_weight(linear.in_proj_b.weight, linear.in_proj_a.weight),
    )
    conv = torch.zeros(1, constants.kernel_size - 1, constants.conv_dim)
    recurrent = torch.zeros(
        2 * constants.num_v_heads,
        constants.head_v_dim,
        constants.head_k_dim,
        dtype=torch.float16,
    )
    compiled = torch.compile(
        _qwen_commons.gdn_token_graph, dynamic=False, fullgraph=True
    )
    core, _, _ = compiled(
        qkvz,
        ba,
        torch.ones(1, 1, 1),
        torch.zeros(1, 1, constants.value_dim),
        conv,
        recurrent,
        *constants.tensors,
        **constants.static(),
    )
    actual = linear.out_proj(core)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def check_qwen4(root: Path) -> None:
    dist.init_process_group("gloo")
    rank: int = dist.get_rank()
    reference: Any = qwen4_model()
    if rank == 0:
        reference.save_pretrained(root)
    dist.barrier()
    ids: torch.Tensor = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]])
    with torch.no_grad():
        expected: torch.Tensor = reference(ids, use_cache=False).logits
    loaded: Any = hf_common.load_model_common(
        root, hf_qwen4_moe, torch.float32, AutoModelForCausalLM, tp_plan="auto"
    )
    for layer, original in zip(loaded.model.layers, reference.model.layers):
        assert layer.mlp.experts.gate_up_proj.shape == (4, 128, 128)
        assert layer.mlp.experts.down_proj.shape == (4, 128, 64)
        assert layer.mlp.gate.weight.device.type == "cpu"
        if layer.ple is not None:
            torch.testing.assert_close(
                layer.ple.ple_embedding.ngram_embedding.weight,
                original.ple.ple_embedding.ngram_embedding.weight,
            )
        if layer.layer_type == "indexed_attention":
            assert (
                layer.self_attn.indexer.index_qk_proj.weight.shape
                == original.self_attn.indexer.index_qk_proj.weight.shape
            )
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(ids, use_cache=False).logits, expected, atol=2e-6, rtol=2e-5
        )
    print(f"Qwen4 TP2 rank {rank}: placement and numerical parity passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    # Force this CPU lane even on hosts with an available MPS accelerator.
    with patch("torch._C._get_accelerator", return_value=torch.device("cpu")):
        check_qwen4(Path(sys.argv[1]))
