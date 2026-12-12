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

"""
E2E token-level comparison: HF stock forward (CPU) vs adapter forward (Spyre).

For each model, runs prefill + 4 greedy decode steps on both CPU (stock HF)
and Spyre (adapter), comparing logits and greedy tokens at each step.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_e2e_token_compare_spyre.py
    pytest -s -vvv tests/spyre/test_e2e_token_compare_spyre.py -k qwen3
"""

from typing import Any, Callable

import pytest
import torch
from transformers import PreTrainedModel

from hf_adapters.auto_spyre_model import dtype_for_model_path
from hf_adapters.hf_common import (
    DEVICE,
    generation_cache_len,
    get_model_dtype,
    move_model_to_spyre,
)
from tests.conftest import (
    encode_generation_inputs,
    load_ref_model,
    resolve_adapter_module_for_test,
)
from tests.model_registry import (
    CAUSAL_PATHS,
    NON_BLOCKING_CAUSAL_MODELS,
    REMOTE_CODE_PATHS,
    xfail_non_blocking,
)

pytestmark = pytest.mark.model_harness("causal")

# Applied inside the test body so that CI's ``--model-path`` reparametrization
# keeps them, and kept here rather than in NON_BLOCKING_CAUSAL_MODELS so that only
# the token compare is affected. 12B mostly hits a ComputeHardwareError, which a
# non-strict xfail catches; 26B-A4B mostly aborts the process (PCIe bus fence),
# which only a skip avoids.
# TODO: drop these once the backend fix for the fault is in the CI image.
_DEVICE_FAULT_REASON = (
    "intermittent device fault (ComputeHardwareError or PCIe bus fence) on the "
    "Spyre run, torch-spyre/torch-spyre#7169"
)
NON_BLOCKING_MODELS: dict[str, str] = {
    "google/gemma-4-12B-it": _DEVICE_FAULT_REASON,
}
SKIPPED_MODELS: dict[str, str] = {
    "google/gemma-4-26B-A4B-it": _DEVICE_FAULT_REASON,
}


def hf_greedy_steps(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    num_decode: int = 4,
) -> list[dict[str, Any]]:
    """Run stock HF model for prefill + N decode steps on CPU."""
    from transformers import DynamicCache

    results = []
    past = DynamicCache(config=model.config)
    ids = input_ids.clone()
    seq_len = ids.shape[1]

    for step in range(num_decode + 1):
        if step == 0:
            position_ids = torch.arange(seq_len).unsqueeze(0)
        else:
            position_ids = torch.tensor([[seq_len + step - 1]])

        with torch.no_grad():
            out = model(
                input_ids=ids,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
            )

        logits = out.logits[0, -1, :].float()
        token = logits.argmax().item()
        results.append({"logits": logits, "token": token, "step": step})
        past = out.past_key_values
        ids = torch.tensor([[token]])

    return results


def adapter_greedy_steps(
    run_forward_fn: Callable,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    num_decode: int = 4,
) -> list[dict[str, Any]]:
    """Run adapter forward on Spyre for prefill + N decode steps."""
    from hf_adapters.hf_common import (
        BLOCK_SIZE,
        _materialize_decode_mask_heads,
        _prefill_cache_inputs,
        _sdpa_compatible_kv_length,
        allocate_kv_caches,
        build_decode_mask,
        build_prefill_mask,
        make_cache_index,
        pad_and_position,
    )

    batch_size = input_ids.shape[0]
    seq_len = input_ids.shape[1]

    cfg = model.config
    vocab_size = getattr(cfg, "vocab_size", None) or cfg.text_config.vocab_size

    actual_lengths = torch.full((batch_size,), seq_len, dtype=torch.long)
    prefill_chunk_size = getattr(model, "_spyre_prefill_chunk_size", None)
    padded_ids, padded_len, prompt_offsets, position_ids = pad_and_position(
        input_ids, actual_lengths, prefill_chunk_size or BLOCK_SIZE
    )
    prompt_offset = (
        prompt_offsets if isinstance(prompt_offsets, int) else prompt_offsets[0].item()
    )

    # Mirror generate()'s per-sequence left-padding bookkeeping (hf_common.py:
    # model._spyre_prompt_offsets = prompt_offsets). The band path reads its left
    # padding out of the mask below, but the sliding-window op path cannot — an
    # offset-and-length window has no way to skip pad columns, so it reads the
    # padding from valid_start, which valid_start_for() pulls from this attribute.
    # A harness that drives _run_forward directly must set it or the op attends the
    # pad K/V (argmax flips while the logit magnitude barely moves).
    model._spyre_prompt_offsets = prompt_offsets
    model._spyre_padded_prompt_len = padded_len

    max_cache_len = generation_cache_len(padded_len, num_decode + 1)
    prefill_kv_len = _sdpa_compatible_kv_length(padded_len)
    dtype = get_model_dtype(model)

    key_caches, value_caches = allocate_kv_caches(
        model, batch_size, max_cache_len, dtype
    )
    chunked_prefill = prefill_chunk_size is not None
    prefill_cache_len = prefill_kv_len if chunked_prefill else max_cache_len
    prefill_key_caches = _prefill_cache_inputs(
        key_caches, prefill_cache_len, chunked_prefill
    )
    prefill_value_caches = _prefill_cache_inputs(
        value_caches, prefill_cache_len, chunked_prefill
    )

    results = []

    query_chunk_size = prefill_chunk_size or padded_len
    with torch.no_grad():
        for chunk_start in range(0, padded_len, query_chunk_size):
            chunk_end = chunk_start + query_chunk_size
            prefill_mask = build_prefill_mask(
                batch_size,
                query_chunk_size,
                prefill_cache_len,
                prompt_offset,
                dtype=dtype,
                query_start=chunk_start,
            )
            logits = run_forward_fn(
                model,
                padded_ids[:, chunk_start:chunk_end].to(DEVICE),
                position_ids[:, chunk_start:chunk_end].to(DEVICE),
                prefill_mask.to(DEVICE),
                prefill_key_caches,
                prefill_value_caches,
                cache_index=make_cache_index(chunk_start, query_chunk_size, DEVICE),
            )
    logits_cpu = logits[:, -1, :].to("cpu")[0].float()[:vocab_size]
    token = logits_cpu.argmax().item()
    results.append({"logits": logits_cpu, "token": token, "step": 0})

    # Single-token decode, mirroring hf_common.generate: each step feeds the token
    # the previous step produced and writes exactly one cache slot, so generated
    # tokens are contiguous from padded_len. (This harness used to reproduce the
    # FMS block walk — BLOCK_SIZE tokens in, one slot written — but generate() no
    # longer does that, and a per-step logits comparison is only meaningful if it
    # exercises the same path production uses.)
    result = torch.cat([padded_ids, torch.tensor([[token]])], dim=1)
    current_cache_len = padded_len

    for step in range(1, num_decode + 1):
        next_input = result[:, -1:].to(DEVICE)
        decode_pos = torch.full(
            (batch_size, 1), current_cache_len - prompt_offset, dtype=torch.long
        )
        decode_mask = build_decode_mask(
            batch_size, max_cache_len, current_cache_len, prompt_offset, dtype=dtype
        )
        decode_mask_heads = getattr(model, "_spyre_decode_mask_num_heads", None)
        if decode_mask_heads:
            decode_mask = _materialize_decode_mask_heads(decode_mask, decode_mask_heads)
        with torch.no_grad():
            logits = run_forward_fn(
                model,
                next_input,
                decode_pos.to(DEVICE),
                decode_mask.to(DEVICE),
                key_caches,
                value_caches,
                cache_index=make_cache_index(current_cache_len, 1, DEVICE),
            )
        last_logits = logits[:, -1, :].to("cpu")[0].float()[:vocab_size]
        current_cache_len += 1

        token = last_logits.argmax().item()
        results.append({"logits": last_logits, "token": token, "step": step})
        result = torch.cat([result, torch.tensor([[token]])], dim=1)

    return results


def _compare_results(
    hf_results: list[dict[str, Any]],
    adapter_results: list[dict[str, Any]],
    tokenizer: Any,
    model_name: str,
) -> list[dict[str, Any]]:
    """Compare HF vs adapter results, return comparison rows."""
    rows = []
    for hf_r, ad_r in zip(hf_results, adapter_results):
        step = hf_r["step"]
        h_logits = hf_r["logits"]
        a_logits = ad_r["logits"]

        min_vocab = min(h_logits.shape[0], a_logits.shape[0])
        h = h_logits[:min_vocab]
        a = a_logits[:min_vocab]

        diff = (h - a).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        h_top1 = h.argmax().item()
        a_top1 = a.argmax().item()
        match = h_top1 == a_top1

        step_label = "prefill" if step == 0 else f"decode-{step}"
        h_str = tokenizer.decode([hf_r["token"]])
        a_str = tokenizer.decode([ad_r["token"]])
        rows.append(
            {
                "model": model_name,
                "step": step_label,
                "hf_token": hf_r["token"],
                "hf_str": h_str,
                "spyre_token": ad_r["token"],
                "spyre_str": a_str,
                "top1_match": match,
                "max_diff": max_diff,
                "mean_diff": mean_diff,
                "hf_nan": h_logits.isnan().any().item(),
                "spyre_nan": a_logits.isnan().any().item(),
            }
        )
    return rows


def _print_table(rows: list[dict[str, Any]]) -> None:
    """Markdown comparison table — one line per step."""
    print("\n## E2E Token Comparison: HF (CPU) vs Adapter (Spyre)\n")
    print(
        "| Model | Step | HF Token | Spyre Token | Match "
        "| Max Diff | Mean Diff | HF NaN | Spyre NaN |"
    )
    print(
        "|-------|------|----------|-------------|-------"
        "|----------|-----------|--------|-----------|"
    )
    for r in rows:
        match = "OK" if r["top1_match"] else "FAIL"
        hf_col = f"{r['hf_token']:>5} {r['hf_str']!r}"
        sp_col = f"{r['spyre_token']:>5} {r['spyre_str']!r}"
        hn = "Yes" if r["hf_nan"] else "No"
        sn = "Yes" if r["spyre_nan"] else "No"
        print(
            f"| {r['model']} | {r['step']} | {hf_col} | {sp_col} "
            f"| {match} | {r['max_diff']:.4f} | {r['mean_diff']:.6f} "
            f"| {hn} | {sn} |"
        )


def _run_model_test(
    model_path: str, num_decode: int = 4, trust_remote_code: bool | None = None
) -> list[dict[str, Any]]:
    """Full comparison for one model. Returns the list of comparison rows."""
    from transformers import AutoTokenizer

    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter = resolve_adapter_module_for_test(
        model_path, trust_remote_code=trust_remote_code
    )

    print(f"\n{'=' * 70}")
    print(f"  {model_path}")
    print(f"{'=' * 70}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    model = load_ref_model(
        model_path=model_path, adapter_mod=adapter, trust_remote_code=trust_remote_code
    )

    prompt = "The capital of France is"
    # The same IDs feed the HF reference and Spyre adapter, keeping the
    # comparison symmetric.
    encoded = encode_generation_inputs(tokenizer, [prompt])
    input_ids = encoded["input_ids"]
    print(f"  Prompt: {prompt!r} ({input_ids.shape[1]} tokens)")

    print("  Running HF reference on CPU ...")
    hf_results = hf_greedy_steps(model, input_ids, num_decode=num_decode)

    # Use bf16/fp16 dtype, requested by the registry or based on the model config.
    # (Spyre does not support float32, so float32 entries will use fp16.)
    spyre_dtype = dtype_for_model_path(
        model_path,
        target_device="spyre",
        trust_remote_code=trust_remote_code,
    )
    move_model_to_spyre(model=model, module=adapter, dtype=spyre_dtype)
    print("  Running adapter on Spyre ...")
    adapter_results = adapter_greedy_steps(
        adapter._run_forward,
        model,
        input_ids,
        num_decode=num_decode,
    )

    return _compare_results(hf_results, adapter_results, tokenizer, model_path)


def token_compare_spyre(
    model_path: str,
    trust_remote_code: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _run_model_test(model_path, trust_remote_code=trust_remote_code)
    mismatches = [r for r in rows if not r["top1_match"]]
    return mismatches, rows


@pytest.mark.parametrize(
    "model_path", xfail_non_blocking(CAUSAL_PATHS, table=NON_BLOCKING_CAUSAL_MODELS)
)
def test_e2e_token_compare_spyre(
    request: pytest.FixtureRequest, model_path: str, trust_remote_code: bool | None
) -> None:
    if model_path in SKIPPED_MODELS:
        pytest.skip(SKIPPED_MODELS[model_path])
    if model_path in NON_BLOCKING_MODELS:
        request.applymarker(
            pytest.mark.xfail(reason=NON_BLOCKING_MODELS[model_path], strict=False)
        )
    mismatches, rows = token_compare_spyre(
        model_path, trust_remote_code=trust_remote_code
    )
    _print_table(rows)
    n_match = sum(1 for r in rows if r["top1_match"])
    print(f"\nTop-1 agreement: {n_match}/{len(rows)} steps")
    assert not mismatches, mismatches
