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
End-to-end Spyre test for multimodal (image→text) VLM adapters.

For each registered ``kind="vlm"`` adapter in ``VISION_MODELS``, loads the full
VLM, prepares it for Spyre (both towers compiled), moves it to Spyre, and
compares the adapter (Spyre) against stock HF (CPU) **token-by-token over prefill
+ N decode steps**. The hard assertion is a per-step logit-vector cosine floor;
per-step top-1 agreement is printed for visibility but not asserted (see below).
This is the same spirit as ``test_e2e_token_compare_spyre`` for causal LMs, which
likewise compares per-step logits — but it asserts the cosine rather than top-1.

  test_vlm_generate_spyre[<key>]
    Builds image+prompt with the processor, runs stock greedy on CPU capturing
    its per-step logits and token ids, then drives the adapter on Spyre
    **teacher-forced on stock's token sequence** (prefill via the adapter's
    deepstack ``_prefill_forward``; decode via the adapter's own single-token
    decode mechanics, but feeding stock's chosen token back each step instead of
    the adapter's argmax). At each step the adapter's full logit vector must stay
    within ``MIN_COSINE`` of stock's. A coherent free-run caption is also printed
    as a human-eyeball diagnostic.

Why cosine, not top-1? Both paths run the same fp16 dtype, so any divergence is
Spyre's native accumulation + the adapter's op decomposition (matmul-RoPE, padded
SDPA) versus CPU's fp16 — not a precision tier. Teacher-forcing
(same prefix both sides) removes greedy-fork amplification, so the cosine cleanly
measures per-step logit fidelity and exercises the full decode path (KV-cache,
masks, RoPE) that a prefill-only check would skip; a real decode bug tanks it. But
top-1 alone is too brittle here: when the next-token distribution has two near-tied
candidates (within fp16 rounding), the tiny substrate difference can flip the
argmax while cosine stays ~0.9999 — benign rounding on a numerically arbitrary
winner, not a regression. Open-ended caption prompts hit such near-ties readily
(the sharp text prompts ``test_e2e_token_compare_spyre`` uses do not, which is why
it can assert top-1). So we assert the cosine and report top-1.

Parametrized off ``VISION_MODELS``; selects ``kind="vlm"`` entries. The comparison
itself lives in ``vlm_compare_spyre``, which the weekly scan's vision evaluator
also calls.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_vlm_e2e_spyre.py
    pytest -s -vvv tests/spyre/test_vlm_e2e_spyre.py -k granite-vision-4.1
"""

import gc
import math
import os
import types
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel

from hf_adapters import AutoSpyreModelForImageTextToText
from hf_adapters.auto_spyre_model import (
    IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
    dtype_for_model_path,
    resolve_adapter_module,
)
from hf_adapters.hf_common import (
    DEVICE,
    PrefillContext,
    _ChunkedPrefillMaskBuilder,
    _materialize_decode_mask_heads,
    _prefill_cache_inputs,
    _sdpa_compatible_kv_length,
    allocate_kv_caches,
    build_decode_mask,
    build_prefill_mask,
    embed_text_tokens,
    generation_cache_len,
    get_model_dtype,
    make_cache_index,
    normalize_generation_inputs,
)
from tests._vision_helpers import (
    VLM_REFERENCE_CACHE_ENV,
    VLMReference,
    build_vlm_batch,
    get_or_create_vlm_reference,
    resolve_model_revision,
    stock_vlm_reference,
)
from tests.conftest import load_ref_model
from tests.model_registry import (
    NON_BLOCKING_VISION_MODELS,
    REMOTE_CODE_PATHS,
    VISION_PATHS,
    xfail_non_blocking,
)

pytestmark = pytest.mark.model_harness("vision")

MAX_NEW_TOKENS = 16
# Decode steps to verify token-by-token (prefill + this many decode steps). Kept
# modest like the causal lane (test_e2e_token_compare_spyre uses 4).
NUM_COMPARE_STEPS = 5
# Per-step logit-vector agreement floor (teacher-forced, so each step is a clean
# same-prefix comparison). This is the hard assertion — a real decode bug tanks
# the cosine. Generous vs measured agreement (~0.99) so benign fp16 substrate
# rounding never trips it, while a genuine regression (cosine << 0.999) does.
MIN_COSINE = 0.99
PROMPT = "Briefly describe this image."


def _adapter_teacher_forced_steps(
    adapter: types.ModuleType,
    model: PreTrainedModel,
    batch: dict[str, torch.Tensor],
    forced_tokens: list[int],
) -> list[torch.Tensor]:
    """Per-step adapter logits on Spyre, teacher-forced on ``forced_tokens``.

    Replicates the adapter ``generate`` single-token decode bookkeeping (KV
    caches, per-step ``decode_pos`` / ``build_decode_mask``, one cache slot
    written per step so ``result`` grows contiguously), but feeds
    ``forced_tokens[i]`` back at each decode step instead of the adapter's own
    argmax — so the adapter sees the *same* prefix as stock and the comparison is
    free of greedy-fork drift. Step 0 is the deepstack prefill (the same
    ``_prefill_forward`` that ``generate`` uses).

    Returns ``[logits_step0, logits_step1, ...]`` (CPU, ``[vocab]`` each) of
    length ``len(forced_tokens)`` — prefill plus one per forced decode token.
    """
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    adapter_inputs = {name: batch[name] for name in adapter._GENERATION_INPUT_NAMES}

    model_d_type = get_model_dtype(model)

    batch_size = input_ids.shape[0]
    n_steps = len(forced_tokens)
    chunk_size: int | None = getattr(model, "_spyre_prefill_chunk_size", None)
    normalized = normalize_generation_inputs(
        input_ids, attention_mask, pad_to_multiple=chunk_size or 512
    )
    padded_ids = normalized.input_ids
    padded_len = normalized.padded_len
    prompt_offsets = normalized.prompt_offsets
    position_ids = normalized.position_ids
    token_aligned_inputs = {
        name: normalized.normalize_token_aligned(
            adapter_inputs.pop(name), pad_value=pad_value
        )
        for name, pad_value in adapter._GENERATION_TOKEN_ALIGNED_INPUTS.items()
    }

    max_cache_len = generation_cache_len(padded_len, n_steps)
    key_caches, value_caches = allocate_kv_caches(
        model, batch_size, max_cache_len, model_d_type
    )

    # Decode state. Every decode step writes exactly one token at
    # ``current_cache_len``, so forced tokens are contiguous from ``padded_len``
    # and ``result`` just grows by one column per step.
    result = padded_ids.clone()
    current_cache_len = padded_len
    per_step_logits = []

    def _write_token(tok_id):
        nonlocal result
        col = torch.full((batch_size, 1), tok_id, dtype=result.dtype)
        result = torch.cat([result, col], dim=1)

    # --- Step 0: multimodal prefill ---
    prefill_kwargs: dict[str, Any] = {}
    prefill_kv_len = max_cache_len
    prefill_query_len = chunk_size or padded_len
    if chunk_size is not None:
        prefill_kv_len = _sdpa_compatible_kv_length(padded_len)
        mask_builder = _ChunkedPrefillMaskBuilder(
            batch_size,
            chunk_size,
            prefill_kv_len,
            prompt_offsets,
            dtype=model_d_type,
            device=DEVICE,
        )
        prefill_mask = mask_builder.build(0)
        prefill_kwargs["prefill_context"] = PrefillContext(
            chunk_size, mask_builder.build
        )
    else:
        prefill_mask = build_prefill_mask(
            batch_size, padded_len, max_cache_len, prompt_offsets, dtype=model_d_type
        )
    logits = adapter._prefill_forward(
        model=model,
        input_ids=padded_ids,
        position_ids=position_ids,
        attention_mask=prefill_mask,
        key_caches=_prefill_cache_inputs(
            key_caches, prefill_kv_len, chunk_size is not None
        ),
        value_caches=_prefill_cache_inputs(
            value_caches, prefill_kv_len, chunk_size is not None
        ),
        cache_index=make_cache_index(0, prefill_query_len, DEVICE),
        logits_to_keep=1,
        **adapter_inputs,
        **token_aligned_inputs,
        **prefill_kwargs,
    )
    per_step_logits.append(logits.to("cpu")[0, -1, :].float())
    _write_token(forced_tokens[0])

    # --- Decode steps teacher-forced on stock's tokens ---
    # One token in, one cache slot written — the same path ``generate`` takes.
    for i in range(1, n_steps):
        # The token to feed is the one appended by the previous step.
        next_input = result[:, -1:].to(DEVICE)
        next_embeds = embed_text_tokens(model, next_input)
        # Absolute position of that token per sequence: its cache column minus
        # the sequence's left-padding offset.
        decode_pos = (current_cache_len - prompt_offsets).unsqueeze(1)  # [B, 1]
        decode_mask = build_decode_mask(
            batch_size,
            max_cache_len,
            current_cache_len,
            prompt_offsets,
            dtype=model_d_type,
        )
        if decode_mask_heads := getattr(model, "_spyre_decode_mask_num_heads", None):
            decode_mask = _materialize_decode_mask_heads(decode_mask, decode_mask_heads)
        logits = adapter._logits_from_embeds(
            model,
            next_embeds,
            decode_pos.to(DEVICE),
            decode_mask.to(DEVICE),
            key_caches,
            value_caches,
            cache_index=make_cache_index(current_cache_len, 1, DEVICE),
            input_ids=next_input,
        )
        per_step_logits.append(logits.to("cpu")[0, -1, :].float())
        current_cache_len += 1
        _write_token(forced_tokens[i])

    return per_step_logits


class VLMCpuReferenceError(RuntimeError):
    """The CPU stage (processor batch or stock reference) failed, before Spyre ran."""


def vlm_compare_spyre(
    model_path: str,
    trust_remote_code: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare the adapter on Spyre against stock HF on CPU for one VLM.

    Stock greedy runs first on CPU (before ``prepare_for_spyre`` patches anything),
    then the adapter runs on Spyre teacher-forced on stock's tokens. Returns
    ``(failures, rows)`` like ``token_compare_spyre``: ``rows`` has one entry per
    compared step (prefill + decode) with ``top1_match`` and ``cosine``;
    ``failures`` holds the steps whose cosine fell below ``MIN_COSINE``, plus a
    ``"free-run"`` entry when the adapter's free-run caption is empty. Shared by
    ``test_vlm_generate_spyre`` and the weekly scan's vision evaluator.
    """
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter: types.ModuleType = resolve_adapter_module(
        model_path,
        mapping=IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
        trust_remote_code=trust_remote_code,
    )
    dtype: torch.dtype = dtype_for_model_path(
        model_path, target_device="spyre", trust_remote_code=trust_remote_code
    )

    try:
        processor, batch = build_vlm_batch(
            model_path, PROMPT, trust_remote_code=trust_remote_code
        )
    except Exception as e:
        raise VLMCpuReferenceError(f"{type(e).__name__}: {e}") from e
    batch["pixel_values"] = batch["pixel_values"].to(dtype)

    tokenizer = processor.tokenizer

    print(f"\n{'=' * 70}")
    print(f"  {model_path}")
    print(f"{'=' * 70}")

    # --- Stock CPU reference (run first, before prepare_for_spyre patches RMSNorm).
    # Capture stock's per-step greedy logits + token ids (the forcing sequence and
    # the per-step top-1 reference), plus its free-run caption for an eyeball. A
    # persistent cache avoids loading or running the CPU model after the first
    # exact model/input/config combination. Even a miss uses only one generation.
    print("  Loading stock CPU reference ...")
    from transformers import AutoModelForImageTextToText

    ref_dtype: torch.dtype = dtype_for_model_path(
        model_path, target_device="cpu", trust_remote_code=trust_remote_code
    )
    model_revision: str | None = resolve_model_revision(model_path, trust_remote_code)
    cache_dir: str | None = os.environ.get(VLM_REFERENCE_CACHE_ENV) or None

    def _compute_reference() -> VLMReference:
        ref_model = load_ref_model(
            model_path=model_path,
            adapter_mod=adapter,
            auto_model_cls=AutoModelForImageTextToText,
            trust_remote_code=trust_remote_code,
        )
        try:
            return stock_vlm_reference(
                model=ref_model,
                processor=processor,
                batch=batch,
                max_new_tokens=MAX_NEW_TOKENS,
                num_compare_steps=NUM_COMPARE_STEPS,
            )
        finally:
            del ref_model
            gc.collect()

    try:
        reference, cache_status = get_or_create_vlm_reference(
            cache_dir=cache_dir,
            model_path=model_path,
            model_revision=model_revision,
            model_dtype=ref_dtype,
            trust_remote_code=trust_remote_code,
            prompt=PROMPT,
            batch=batch,
            max_new_tokens=MAX_NEW_TOKENS,
            num_compare_steps=NUM_COMPARE_STEPS,
            compute=_compute_reference,
        )
    except Exception as e:
        raise VLMCpuReferenceError(f"{type(e).__name__}: {e}") from e
    ref_logits = reference.logits
    ref_tokens = reference.token_ids
    ref_text = reference.text
    if cache_status == "hit":
        print(f"  Stock CPU reference cache hit: {cache_dir}")
    elif cache_dir is None:
        print(f"  Stock CPU reference generated ({VLM_REFERENCE_CACHE_ENV} unset)")
    elif model_revision is None:
        print("  Stock CPU reference generated (model revision is not immutable)")
    elif cache_status == "saved":
        print(f"  Stock CPU reference generated and cached: {cache_dir}")
    else:
        print(f"  Stock CPU reference generated (cache write failed: {cache_dir})")

    # --- Adapter on Spyre ---
    print("  Loading model for Spyre ...")
    model = AutoSpyreModelForImageTextToText.from_pretrained(
        model_name_or_path=model_path, dtype=dtype, trust_remote_code=trust_remote_code
    )

    # Per-step adapter logits on Spyre, teacher-forced on stock's tokens (so the
    # comparison is free of greedy-fork drift while still exercising decode).
    print(f"  Running adapter prefill + {len(ref_tokens) - 1} forced decode steps ...")
    with torch.no_grad():
        sp_logits = _adapter_teacher_forced_steps(adapter, model, batch, ref_tokens)

    # Free-run caption — human-eyeball diagnostic + non-degeneracy check only.
    print("  Running adapter free-run generate (diagnostic) ...")
    prompt_len: int = batch["input_ids"].shape[1]
    with torch.no_grad():
        adapter_sequences = model.generate(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            **batch,
        )
    adapter_text: str = tokenizer.decode(
        adapter_sequences[0, prompt_len:], skip_special_tokens=True
    )
    del model
    gc.collect()

    # --- Per-step logit cosine (the failure criterion) + top-1 agreement (reported) ---
    # Teacher-forced, so every step is a clean same-prefix comparison. The cosine
    # floor is the hard check: a real decode bug (KV-cache, mask, RoPE) tanks the
    # whole logit vector. Top-1 agreement is printed for visibility but is NOT a
    # failure — a single near-tie (two candidates within fp16 rounding) can flip
    # the argmax while cosine stays ~0.9999, which is benign substrate rounding,
    # not a regression.
    print("  step      | stock top1          | spyre top1          | match | cosine")
    rows: list[dict[str, Any]] = []
    for step, (rl, sl) in enumerate(zip(ref_logits, sp_logits)):
        n: int = min(rl.shape[-1], sl.shape[-1])
        rl, sl = rl[:n], sl[:n]
        r_top1: int = int(rl.argmax())
        s_top1: int = int(sl.argmax())
        cosine: float = F.cosine_similarity(rl, sl, dim=-1).item()
        ok: bool = r_top1 == s_top1
        label: str = "prefill" if step == 0 else f"decode-{step}"
        print(
            f"  {label:>9} | {r_top1:>6} {tokenizer.decode([r_top1])!r:>11} "
            f"| {s_top1:>6} {tokenizer.decode([s_top1])!r:>11} "
            f"| {'OK' if ok else 'tie?':>5} | {cosine:.6f}"
        )
        rows.append(
            {
                "step": label,
                "stock_top1": r_top1,
                "spyre_top1": s_top1,
                "top1_match": ok,
                "cosine": cosine,
            }
        )
    n_top1_match: int = sum(r["top1_match"] for r in rows)
    print(f"  top-1 agreement: {n_top1_match}/{len(rows)} steps (reported)")
    print(f"  stock:   {ref_text!r}")
    print(f"  adapter free-run: {adapter_text!r}")

    # ``not isfinite`` first: NaN/inf logits give a NaN cosine, and ``NaN < x`` is
    # False, so a plain floor test would let a broken step pass.
    failures: list[dict[str, Any]] = [
        r for r in rows if not math.isfinite(r["cosine"]) or r["cosine"] < MIN_COSINE
    ]
    if len(adapter_text) == 0:
        failures.append({"step": "free-run", "reason": "empty caption"})
    return failures, rows


@pytest.mark.parametrize(
    "model_path", xfail_non_blocking(VISION_PATHS, table=NON_BLOCKING_VISION_MODELS)
)
def test_vlm_generate_spyre(model_path: str, trust_remote_code: bool | None) -> None:
    failures, _ = vlm_compare_spyre(model_path, trust_remote_code=trust_remote_code)

    assert not any(
        f["step"] == "free-run" for f in failures
    ), "adapter generated an empty string"
    low_cosine: list[dict[str, Any]] = [f for f in failures if "cosine" in f]
    assert not low_cosine, (
        f"adapter logits drifted below cosine {MIN_COSINE} (teacher-forced) at: "
        + ", ".join(f"{f['step']}: {f['cosine']:.6f}" for f in low_cosine)
    )


# Checkpoints whose vision tower runs through ``_gemma_commons.prefill_vision_tower``
# (per-layer compiled blocks), the path that lays multi-image batches out
# batch-outer (hf-adapters#947). The unified-core checkpoints (12B, 26B-A4B) are
# left out: their stock CPU reference costs tens of GB per leg.
GEMMA4_MULTI_IMAGE_PATHS: list[str] = ["google/gemma-4-E2B-it"]
# Per-patch cosine floors against stock CPU. Measured on gemma-4-E2B with the
# two smoke-test images: mean 0.99988, min 0.98878. A mixed-up image row (the
# interleaving hazard the batch-outer layout guards against) drops far below.
MIN_MULTI_IMAGE_MEAN_COSINE = 0.999
MIN_MULTI_IMAGE_PATCH_COSINE = 0.95


def _flat_image_features(features: Any) -> torch.Tensor:
    """Stock ``get_image_features`` output as one ``[patches, H]`` tensor."""
    features = getattr(features, "pooler_output", features)
    if isinstance(features, (list, tuple)):
        return torch.cat(list(features), dim=0)
    return features.reshape(-1, features.shape[-1])


@pytest.mark.parametrize("model_path", GEMMA4_MULTI_IMAGE_PATHS)
def test_gemma4_multi_image_features_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    """Two images through the gemma-4 vision tower: batch-outer, and stock-equal.

    The VLM e2e above runs one image, where the batch-outer re-layout is a
    no-op. Here each compiled vision block must receive the image batch
    outermost on device, and the per-patch features must match stock CPU.
    """
    if model_path not in GEMMA4_MULTI_IMAGE_PATHS:
        pytest.skip(f"{model_path} does not run the per-block gemma-4 vision tower")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from hf_adapters import hf_gemma4_mm
    from tests._vision_helpers import load_smoke_test_images

    images = [image for _, _, image in load_smoke_test_images()][:2]
    assert len(images) == 2, "need two smoke-test images"
    processor = AutoProcessor.from_pretrained(model_path)
    inputs = processor.image_processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    position_ids = inputs["image_position_ids"]

    # Stock reference first: prepare_for_spyre patches Gemma's RMSNorm globally.
    ref_model = load_ref_model(
        model_path=model_path,
        adapter_mod=hf_gemma4_mm,
        auto_model_cls=AutoModelForImageTextToText,
        trust_remote_code=trust_remote_code,
    )
    try:
        with torch.no_grad():
            ref = _flat_image_features(
                ref_model.model.get_image_features(
                    pixel_values.to(ref_model.dtype), position_ids
                )
            ).float()
    finally:
        del ref_model
        gc.collect()

    dtype = dtype_for_model_path(
        model_path, target_device="spyre", trust_remote_code=trust_remote_code
    )
    model = AutoSpyreModelForImageTextToText.from_pretrained(
        model_name_or_path=model_path, dtype=dtype, trust_remote_code=trust_remote_code
    )
    blocks = model._spyre_gemma4_vision_blocks
    outer_sizes: list[int] = []

    def _recording(block: Any) -> Any:
        def run(state: Any, hidden_states: torch.Tensor, *args: Any) -> Any:
            outer_sizes.append(hidden_states.device_tensor_layout().device_size[0])
            return block(state, hidden_states, *args)

        return run

    original_blocks = list(blocks)
    blocks[:] = [_recording(block) for block in original_blocks]
    try:
        with torch.no_grad():
            got = hf_gemma4_mm._image_features(
                model, pixel_values.to(dtype), position_ids
            )
    finally:
        blocks[:] = original_blocks
        del model
        gc.collect()
    got = got.float().reshape(-1, got.shape[-1]).cpu()

    assert outer_sizes == [len(images)] * len(original_blocks), (
        "vision blocks did not receive the image batch outermost on device: "
        f"outer device dims {outer_sizes}"
    )
    assert got.shape == ref.shape
    cosine = F.cosine_similarity(got, ref, dim=-1)
    print(f"  per-patch cosine: mean={cosine.mean():.5f} min={cosine.min():.5f}")
    assert torch.isfinite(cosine).all()
    assert cosine.mean() >= MIN_MULTI_IMAGE_MEAN_COSINE
    assert cosine.min() >= MIN_MULTI_IMAGE_PATCH_COSINE
