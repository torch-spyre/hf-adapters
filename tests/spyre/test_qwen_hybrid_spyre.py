# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre parity tests for the Qwen3.5 / Qwen4 hybrid (DeltaNet) adapters.

Unlike ``test_model_components_spyre.py``, these run a tiny random hybrid
model end to end: chunked prefill followed by decode, checking logits and the
carried recurrent/conv/indexer caches against stock Transformers. The
``*_tp_*`` tests need two torchrun ranks and are skipped otherwise::

    pytest -s -vvv tests/spyre/test_qwen_hybrid_spyre.py
    torchrun --nproc-per-node=2 -m pytest -s -vvv tests/spyre/test_qwen_hybrid_spyre.py -k tp
"""

import copy
import tempfile
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.distributed as dist
from transformers import (
    AutoModelForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
)

from hf_adapters import (
    _qwen_commons,
    hf_common,
    hf_qwen3_5,
    hf_qwen3_5_moe,
    hf_qwen4_moe,
)
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM

pytestmark = pytest.mark.requires_spyre


def _keep_fp32_rotary(model: Any, dtype: torch.dtype) -> None:
    """Cast ``model`` to ``dtype`` while keeping FP32 rotary buffers, as from_pretrained does."""
    rotary: Any = model.model.rotary_emb
    frequencies: dict[str, torch.Tensor] = {
        name: getattr(rotary, name).clone()
        for name in ("inv_freq", "original_inv_freq")
    }
    torch.nn.Module.to(model, dtype=dtype)
    for name, frequency in frequencies.items():
        setattr(rotary, name, frequency)


def qwen3_5_model(
    moe: bool,
    dtype: torch.dtype = torch.float32,
    *,
    key_heads: int = 1,
    key_head_dim: int = 128,
    value_head_dim: int = 128,
) -> Any:
    torch.random.default_generator.manual_seed(351)
    config_type: Any = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    config: Any = config_type(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=2,
        linear_key_head_dim=key_head_dim,
        linear_value_head_dim=value_head_dim,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        eos_token_id=2,
        pad_token_id=0,
    )
    model: Any = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or name.endswith(("A_log", "dt_bias")):
                parameter.add_(0.05 * torch.randn_like(parameter))
    _keep_fp32_rotary(model, dtype)
    return model


def qwen4_config() -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=3,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[1],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        eos_token_id=2,
        pad_token_id=0,
    )


def qwen4_model(
    dtype: torch.dtype = torch.float32, *, indexer_budget: int | None = None
) -> Qwen4MoeForCausalLM:
    # These are CPU reference weights. Global seeding initializes Spyre too,
    # making CPU torchrun workers contend for the pod's devices.
    torch.random.default_generator.manual_seed(867)
    config: Qwen4MoeTextConfig = qwen4_config()
    if indexer_budget is not None:
        config.indexer_budget = indexer_budget
    config._attn_implementation = "sdpa"
    model: Qwen4MoeForCausalLM = Qwen4MoeForCausalLM(config)
    model.eval()
    _keep_fp32_rotary(model, dtype)
    with torch.no_grad():
        # Nonzero learned norm offsets exercise grouping and cast boundaries.
        for name, parameter in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.add_(0.05 * torch.randn_like(parameter))
    model.requires_grad_(False)
    return model


def _run_chunks(
    adapter: ModuleType,
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    device: str,
) -> tuple[torch.Tensor, list[Any], list[Any]]:
    """Run ``input_ids`` through ``adapter`` as chunked prefill (size > 1) / decode (size 1)."""
    assert sum(chunks) == input_ids.shape[1]
    dtype: torch.dtype = next(model.parameters()).dtype
    capacity: int = hf_common.generation_cache_len(input_ids.shape[1], 1)
    prefill_capacity: int = hf_common._sdpa_compatible_kv_length(
        max(hf_common.BLOCK_SIZE, sum(size for size in chunks if size > 1))
    )
    keys: list[Any]
    values: list[Any]
    keys, values = adapter._allocate_caches(
        model, input_ids.shape[0], capacity, dtype, device
    )
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    outputs: list[torch.Tensor] = []
    start: int = 0
    for size in chunks:
        prefill: bool = size > 1
        query_positions: torch.Tensor = torch.arange(start, start + size)
        extent: int = prefill_capacity if prefill else capacity
        key_positions: torch.Tensor = torch.arange(extent)
        valid_keys: torch.Tensor = torch.nn.functional.pad(
            validity[:, :extent], (0, max(0, extent - validity.shape[1])), value=False
        )
        allowed: torch.Tensor = (
            (key_positions[None, :] <= query_positions[:, None])[None]
            & valid_keys[:, None, :]
            & validity[:, start : start + size, None]
        )
        mask: torch.Tensor = torch.where(
            allowed[:, None], 0.0, torch.finfo(torch.float16).min / 2
        ).to(dtype)
        output: torch.Tensor = adapter._run_forward(
            model,
            input_ids[:, start : start + size].to(device),
            positions[:, start : start + size].to(device),
            mask.to(device),
            hf_common._prefill_cache_inputs(keys, prefill_capacity, prefill),
            hf_common._prefill_cache_inputs(values, prefill_capacity, prefill),
            query_positions.to(device),
        )
        outputs.append(output.cpu())
        start += size
    return torch.cat(outputs, dim=1)[..., : model.config.vocab_size], keys, values


def run_qwen3_5_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    return _run_chunks(hf_qwen3_5, model, input_ids, validity, chunks, device)


def run_qwen4_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[hf_qwen4_moe.CacheEntry], list[hf_qwen4_moe.CacheEntry]]:
    return _run_chunks(hf_qwen4_moe, model, input_ids, validity, chunks, device)


def _qwen4_eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _qwen4_cpu_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cpu()
    return value


def _qwen4_report_top1_mismatches(
    actual: torch.Tensor, expected: torch.Tensor, validity: torch.Tensor
) -> None:
    actual_top: torch.Tensor = actual.argmax(-1)
    expected_top: torch.Tensor = expected.argmax(-1)
    positions: list[list[int]] = (
        (validity & (actual_top != expected_top)).nonzero().tolist()
    )
    for batch, position in positions:
        observed: torch.Tensor = actual[batch, position].float()
        reference: torch.Tensor = expected[batch, position].float()
        scores: torch.Tensor = reference.topk(2).values
        print(
            f"hybrid mismatch batch={batch} position={position} "
            f"CPU={expected_top[batch, position].item()} "
            f"Spyre={actual_top[batch, position].item()} "
            f"margin={(scores[0] - scores[1]).item()} "
            f"max_error={(observed - reference).abs().max().item()} "
            f"max_logit={reference.abs().max().item()}",
            flush=True,
        )


def _qwen4_check_stage_output(
    actual: Any,
    expected: Any,
    stage: str,
    validity: torch.Tensor | None = None,
) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for index, (got, wanted) in enumerate(zip(actual, expected, strict=True)):
            _qwen4_check_stage_output(got, wanted, f"{stage}[{index}]", validity)
        return
    assert isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
    if stage.endswith(".token[2]") or (
        ".token.call" in stage and stage.endswith("[2]")
    ):
        actual = _qwen_commons.join_hilo(
            *actual.cpu().reshape(2, -1, *actual.shape[-2:])
        )
        expected = _qwen_commons.join_hilo(
            *expected.reshape(2, -1, *expected.shape[-2:])
        )
    actual = actual.cpu()
    if validity is not None:
        # Padding-only rows have no reference attention result. Check all live
        # token rows; convolution and recurrent state still compare in full.
        if expected.ndim >= 3 and expected.shape[:2] == validity.shape:
            actual, expected = actual[validity], expected[validity]
        elif expected.ndim == 2 and expected.shape[0] == validity.numel():
            active_rows: torch.Tensor = validity.flatten()
            actual, expected = actual[active_rows], expected[active_rows]
        elif (
            expected.ndim == 4
            and (expected.shape[0], expected.shape[2]) == validity.shape
        ):
            actual = actual.movedim(2, 1)[validity]
            expected = expected.movedim(2, 1)[validity]
    maximum = expected.float().abs().max().item()

    def failure_message(message: str) -> str:
        return f"Qwen4 device stage {stage}: {message}"

    torch.testing.assert_close(
        actual,
        expected,
        atol=max(1e-6, 0.02 * maximum),
        rtol=0.02,
        msg=failure_message,
    )


def _qwen4_checked_stage(
    actual: Callable[..., Any], expected: Callable[..., Any], stage: str
) -> Callable[..., Any]:
    def checked(*args: Any, **kwargs: Any) -> Any:
        got: Any = actual(*args, **kwargs)
        wanted: Any = expected(*(_qwen4_cpu_value(value) for value in args), **kwargs)
        _qwen4_check_stage_output(got, wanted, stage)
        return got

    return checked


@torch.no_grad()
def test_qwen4_device_stage_lowering_spyre(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check compiled stages with identical inputs, before drift can accumulate."""
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        context.setattr(torch, "compile", _qwen4_eager)
        hf_qwen4_moe.prepare_for_spyre(reference, use_native_cpu=False)
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual_blocks: list[hf_qwen4_moe.Stages] = getattr(
        adapted, "_spyre_compiled_blocks"
    )
    expected_blocks: list[hf_qwen4_moe.Stages] = getattr(
        reference, "_spyre_compiled_blocks"
    )
    for index, (actual, expected) in enumerate(
        zip(actual_blocks, expected_blocks, strict=True)
    ):
        for name, function in actual.items():
            actual[name] = _qwen4_checked_stage(
                function, expected[name], f"{index}.{name}"
            )
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
    ):
        setattr(
            adapted,
            name,
            _qwen4_checked_stage(
                getattr(adapted, name), getattr(reference, name), name
            ),
        )
    ids = torch.randint(3, 128, (2, 129))
    validity = torch.ones_like(ids, dtype=torch.bool)
    run_qwen4_chunks(adapted, ids, validity, [64, 64, 1], device=hf_common.DEVICE)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen4_hybrid_chunks_and_decode_spyre(padded: bool) -> None:
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    # The native reference must run before preparation changes model modules.
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    print(f"hybrid minimum cosine={cosine[validity].min().item()}", flush=True)
    _qwen4_report_top1_mismatches(actual, expected, validity)
    assert cosine[validity].min().item() > 0.999
    # Equal FP16 maxima can select different token IDs across devices. Require
    # the chosen token to attain the exact native maximum, including ties.
    selected_native_scores: torch.Tensor = expected.gather(
        -1, actual.argmax(-1, keepdim=True)
    ).squeeze(-1)
    torch.testing.assert_close(
        selected_native_scores[validity], expected.amax(-1)[validity], atol=0, rtol=0
    )
    repeated, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen4_dense_attention_matches_cpu_indexer_path_spyre(
    monkeypatch: pytest.MonkeyPatch, padded: bool
) -> None:
    """Skipping the indexer must preserve device logits and state bit for bit."""
    reference = qwen4_model(torch.float16, indexer_budget=1024)
    adapted = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    allocate = hf_qwen4_moe._allocate_caches

    def allocate_cpu_indexer_caches(
        model: Any,
        batch_size: int,
        max_cache_len: int,
        dtype: torch.dtype,
        device: str | torch.device,
    ) -> tuple[list[hf_qwen4_moe.CacheEntry], list[hf_qwen4_moe.CacheEntry]]:
        keys, values = allocate(model, batch_size, max_cache_len, dtype, device)
        auxiliary = keys[-1]
        assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
        auxiliary.use_dense_attention = False
        return keys, values

    chunks: list[int] = [64, 64, 1, 1, 1]
    with monkeypatch.context() as context:
        context.setattr(hf_qwen4_moe, "_allocate_caches", allocate_cpu_indexer_caches)
        baseline, baseline_keys, baseline_values = run_qwen4_chunks(
            adapted, ids, validity, chunks, device=hf_common.DEVICE
        )
    actual, keys, values = run_qwen4_chunks(
        adapted, ids, validity, chunks, device=hf_common.DEVICE
    )
    auxiliary = keys[-1]
    assert isinstance(auxiliary, hf_qwen4_moe.Qwen4AuxiliaryCache)
    assert auxiliary.use_dense_attention
    assert auxiliary.cache.get_compression_tail(1) is None
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    for original_caches, optimized_caches in (
        (baseline_keys[:-1], keys[:-1]),
        (baseline_values[:-1], values[:-1]),
    ):
        for original, optimized in zip(original_caches, optimized_caches, strict=True):
            assert isinstance(original, torch.Tensor)
            assert isinstance(optimized, torch.Tensor)
            torch.testing.assert_close(original.cpu(), optimized.cpu(), atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    assert cosine[validity].min().item() > 0.999


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("dense_attention", [False, True])
@torch.no_grad()
def test_qwen4_tp_generation_spyre(
    monkeypatch: pytest.MonkeyPatch, dense_attention: bool
) -> None:
    reference = qwen4_model(
        torch.float16, indexer_budget=1024 if dense_attention else None
    )
    ids = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected = reference.generate(input_ids=ids, **kwargs)
    normalized = hf_common.normalize_generation_inputs(
        input_ids=ids, pad_to_multiple=hf_common.BLOCK_SIZE
    )
    prefill_validity: torch.Tensor = normalized.normalize_token_aligned(
        torch.ones_like(ids), pad_value=0
    ).bool()
    with tempfile.TemporaryDirectory(prefix="qwen4-tp-") as local_checkpoint:
        paths = [local_checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()

    for index, layer in enumerate(reference.model.layers):
        if layer.ple is not None:
            actual_ple: Any = loaded.model.layers[index].ple
            for name, expected_buffer in layer.ple.named_buffers():
                actual_buffer: torch.Tensor = actual_ple.get_buffer(name)
                torch.testing.assert_close(
                    actual_buffer.cpu(),
                    expected_buffer,
                    atol=0,
                    rtol=0,
                    msg=f"Qwen4 TP layer {index} PLE buffer {name}",
                )
    sharded = copy.deepcopy(reference)
    for layer in sharded.model.layers:
        experts: Any = layer.mlp.experts
        intermediate: int = experts.gate_up_proj.shape[1] // 2
        width: int = intermediate // dist.get_world_size()
        start: int = dist.get_rank() * width
        stop: int = start + width
        experts.gate_up_proj = torch.nn.Parameter(
            torch.cat(
                (
                    experts.gate_up_proj[:, start:stop],
                    experts.gate_up_proj[:, intermediate + start : intermediate + stop],
                ),
                dim=1,
            ),
            requires_grad=False,
        )
        experts.down_proj = torch.nn.Parameter(
            experts.down_proj[:, :, start:stop].contiguous(), requires_grad=False
        )
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        context.setattr(torch, "compile", _qwen4_eager)
        hf_qwen4_moe.prepare_for_spyre(reference, use_native_cpu=False)
        hf_qwen4_moe.prepare_for_spyre(sharded, use_native_cpu=False)

    recordings: dict[str, list[Any]] = {}

    def snapshot(value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(snapshot(part) for part in value)
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        return value

    def record_stage(
        function: Callable[..., Any],
        stage: str,
        shard: Callable[..., Any] | None = None,
    ) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            output: Any = function(*args, **kwargs)
            wanted: Any = shard(*args, **kwargs) if shard is not None else output
            recordings.setdefault(stage, []).append(snapshot(wanted))
            return output

        return recorded

    for index, stages in enumerate(reference._spyre_compiled_blocks):
        for name, function in stages.items():
            shard: Callable[..., Any] | None = (
                sharded._spyre_compiled_blocks[index][name]
                if name in {"prefill_experts", "decode_experts"}
                else None
            )
            stages[name] = record_stage(function, f"{index}.{name}", shard)
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
        "_spyre_lm_head_forward",
    ):
        if hasattr(reference, name):
            setattr(reference, name, record_stage(getattr(reference, name), name))
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        cpu_result: Any = hf_common.generate(
            hf_qwen4_moe._run_forward, reference, input_ids=ids, **kwargs
        )
    torch.testing.assert_close(cpu_result.sequences, expected.sequences)

    def replay_stage(function: Callable[..., Any], stage: str) -> Callable[..., Any]:
        call: int = 0

        def replayed(*args: Any, **kwargs: Any) -> Any:
            nonlocal call
            output: Any = function(*args, **kwargs)
            wanted: Any = recordings[stage][call]
            if stage == "_spyre_lm_head_forward":
                assert isinstance(output, torch.Tensor)
                assert isinstance(wanted, torch.Tensor)
                # The public loader defers the prefill head to the last row;
                # the CPU forward recorded logits for the complete chunk.
                wanted = wanted[:, -output.shape[1] :]
            _qwen4_check_stage_output(
                output,
                wanted,
                f"TP{dist.get_rank()}.{stage}.call{call}",
                prefill_validity,
            )
            call += 1
            return output

        return replayed

    for index, actual_stages in enumerate(loaded._spyre_compiled_blocks):
        for name, function in actual_stages.items():
            actual_stages[name] = replay_stage(function, f"{index}.{name}")
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
        "_spyre_lm_head_forward",
    ):
        if hasattr(loaded, name):
            setattr(loaded, name, replay_stage(getattr(loaded, name), name))

    def checked_validity(attention_mask: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = hf_common.query_validity_mask(attention_mask)
        wanted: torch.Tensor = hf_common.query_validity_mask(attention_mask.cpu())
        torch.testing.assert_close(output.cpu(), wanted, atol=0, rtol=0)
        return output

    monkeypatch.setattr(hf_qwen4_moe, "query_validity_mask", checked_validity)
    actual = loaded.generate(input_ids=ids, **kwargs)
    print(f"TP native sequences={expected.sequences.tolist()}", flush=True)
    print(f"TP Spyre sequences={actual.sequences.cpu().tolist()}", flush=True)
    for step, (got, wanted) in enumerate(zip(actual.logits, expected.logits)):
        scores: torch.Tensor = wanted.float().topk(2).values
        print(
            f"TP step={step} native margin={(scores[:, 0] - scores[:, 1]).tolist()} "
            f"max_error={(got.cpu().float() - wanted.float()).abs().amax(-1).tolist()}",
            flush=True,
        )
    torch.testing.assert_close(actual.sequences.cpu(), expected.sequences)
    for got, wanted in zip(actual.logits, expected.logits):
        assert torch.isfinite(got.cpu()).all()
        cosine = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.99


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_qwen3_5_device_deltanet_chunks_spyre(
    monkeypatch: pytest.MonkeyPatch, moe: bool, padded: bool
) -> None:
    reference: Any = qwen3_5_model(moe, torch.float16)
    adapted: Any = copy.deepcopy(reference)
    ids: torch.Tensor = torch.randint(3, 128, (2 if padded else 1, 131))
    validity: torch.Tensor = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    expected: torch.Tensor = reference(
        ids, attention_mask=validity.long(), position_ids=positions, use_cache=False
    ).logits
    adapter: Any = hf_qwen3_5_moe if moe else hf_qwen3_5
    hf_common.move_model_to_spyre(adapted, adapter, torch.float16)

    def unexpected_cpu_recurrence(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Spyre DeltaNet must not call CPU convolution/recurrence")

    monkeypatch.setattr(hf_qwen3_5, "_delta_recurrence", unexpected_cpu_recurrence)
    monkeypatch.setattr(hf_qwen3_5, "_causal_conv_decode", unexpected_cpu_recurrence)
    actual, keys, values = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} minimum cosine={cosine[validity].min().item()}",
        flush=True,
    )
    assert cosine[validity].min().item() > 0.999
    for index in (0, 2):
        assert keys[index].device.type == "spyre"
        assert values[index].device.type == "spyre"
        assert values[index].dtype == torch.float16
        assert keys[index].cpu().count_nonzero() > 0
        assert values[index].cpu().count_nonzero() > 0
    repeated, _, _ = run_qwen3_5_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@torch.no_grad()
def test_qwen3_5_tp_device_deltanet_generation_spyre(moe: bool) -> None:
    if not dist.is_initialized() or dist.get_world_size() != 2:
        pytest.skip("Requires two Spyre ranks")
    reference: Any = qwen3_5_model(moe, torch.float16)
    ids: torch.Tensor = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected: Any = reference.generate(input_ids=ids, **kwargs)
    with tempfile.TemporaryDirectory(prefix="qwen35-device-tp-") as checkpoint:
        paths: list[str] = [checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        model: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()
    actual: Any = model.generate(input_ids=ids, **kwargs)
    torch.testing.assert_close(
        actual.sequences.cpu(), expected.sequences, atol=0, rtol=0
    )
    for got, wanted in zip(actual.logits, expected.logits, strict=True):
        cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.999
    print(
        f"Qwen3.5 {'MoE' if moe else 'Dense'} rank {dist.get_rank()}: generation passed",
        flush=True,
    )
