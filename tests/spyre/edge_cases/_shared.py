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
Shared scaffolding for the Spyre edge-case test files.

Each per-case file under this directory imports ``run_*`` from here. The
runners load the Spyre model once per call (i.e. once per pytest item), run a
single edge case, and return ``(ok: bool, detail: str)``. Tests assert ``ok``.

Cases that need an HF reference forward capture it on CPU **before** the
``prepare_for_spyre`` move (the RMSNorm patch is global), mirroring the
ordering discipline from the previous one-process driver.
"""

from __future__ import annotations

import gc
import time
import weakref

from transformers import (
    AutoTokenizer,
    PreTrainedModel,
)

from hf_adapters import AutoSpyreModelForCausalLM
from tests._generate_edge_case_helpers import (
    CASES,
    EOS_CASES,
    forced_eos_expected,
    greedy_token_ids,
    hf_reference_outputs,
    make_prompts,
)
from tests.conftest import (
    encode_generation_inputs,
    load_ref_model,
    resolve_adapter_module_for_test,
)
from tests.model_registry import REMOTE_CODE_PATHS


def _load_spyre_model(
    model_path: str, trust_remote_code: bool | None = None
) -> PreTrainedModel:
    print(f"  Loading {model_path} on Spyre ...")
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    t0 = time.time()
    model = AutoSpyreModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    print(f"  Spyre load+prepare: {time.time() - t0:.1f}s")
    return model


# Weak references to every model loaded by ``_setup``. Spyre models hold
# reference cycles (``model.generate`` and ``model.forward`` are bound methods
# stored on the instance), so dropping the last name does not free them; only
# a cyclic ``gc.collect()`` after every caller has dropped its references does.
_LOADED_MODELS: list[weakref.ref[PreTrainedModel]] = []


def _release_loaded_models() -> list[str]:
    """Collect released models; return descriptions of any still alive."""
    gc.collect()
    alive = [model for ref in _LOADED_MODELS if (model := ref()) is not None]
    _LOADED_MODELS[:] = [weakref.ref(model) for model in alive]
    return [f"{type(model).__name__} on {model.device}" for model in alive]


def _setup(
    model_path: str,
    need_ref: bool,
    trust_remote_code: bool | None = None,
):
    # A large model loaded twice exceeds Spyre device memory. The allocator then
    # runs Python GC from inside the weight-upload threads to free the previous
    # model while uploads are in flight. Refuse to load while one is still alive.
    leaked = _release_loaded_models()
    if leaked:
        raise RuntimeError(
            "edge-case models from an earlier test are still alive "
            f"({', '.join(leaked)}); delete every reference before loading again"
        )
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    adapter = resolve_adapter_module_for_test(
        model_path, trust_remote_code=trust_remote_code
    )

    ref_model = (
        load_ref_model(
            model_path, adapter_mod=adapter, trust_remote_code=trust_remote_code
        )
        if need_ref
        else None
    )
    if ref_model is not None:
        _LOADED_MODELS.append(weakref.ref(ref_model))
    spyre_model = _load_spyre_model(model_path, trust_remote_code=trust_remote_code)
    _LOADED_MODELS.append(weakref.ref(spyre_model))
    return model_path, tokenizer, ref_model, spyre_model


def _teardown() -> None:
    """Free the models from ``_setup`` once the caller has deleted its names.

    Call it as ``del model, ref_model`` followed by ``_teardown()``, in a
    ``finally`` block. Passing the models in instead would keep the caller's
    references alive, and so would a failed test's traceback. It does not
    raise, so it never hides the test's own failure: ``_setup`` checks for
    leaks before the next load. That check runs after pytest has released the
    previous test's captured log records, which can hold a model through a
    logged exception's traceback (``exc_info=True``) until then.
    """
    _release_loaded_models()


def run_greedy_case(
    model_path: str, case_id: str, trust_remote_code: bool | None = None
) -> tuple[bool, str]:
    """Greedy-generate case: HF reference == Spyre output, per row."""
    info, tokenizer, ref_model, model = _setup(
        model_path, need_ref=True, trust_remote_code=trust_remote_code
    )
    try:
        targets, max_new = CASES[case_id]
        prompts = make_prompts(tokenizer, targets)
        hf_outputs = hf_reference_outputs(ref_model, tokenizer, prompts, max_new)
        encoded = encode_generation_inputs(tokenizer, prompts)
        t0 = time.time()
        sequences = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
        )
        spyre_outputs = tokenizer.batch_decode(
            sequences[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        elapsed = time.time() - t0
        ok = all(hf.strip() == sp.strip() for hf, sp in zip(hf_outputs, spyre_outputs))
        detail = "" if ok else f"hf={hf_outputs!r} spyre={spyre_outputs!r}"
        print(f"  {case_id}: {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")
        return ok, detail
    finally:
        del model, ref_model
        _teardown()


def run_eos_case(
    model_path: str, case_id: str, trust_remote_code: bool | None = None
) -> tuple[bool, str]:
    """Forced-EOS case: shared eos_token_id stops each row at its requested offset."""
    info, tokenizer, ref_model, model = _setup(
        model_path, need_ref=True, trust_remote_code=trust_remote_code
    )
    try:
        eos_offsets, max_new = EOS_CASES[case_id]
        batch_size = len(eos_offsets)
        prompts = make_prompts(tokenizer, [5] * batch_size)
        per_prompt_ids = [
            greedy_token_ids(ref_model, tokenizer, p, max_new) for p in prompts
        ]
        from tests._generate_edge_case_helpers import pick_forced_eos_id

        eos_id = pick_forced_eos_id(per_prompt_ids, eos_offsets)
        if eos_id is None:
            import pytest

            pytest.skip("no clean shared eos token at requested offsets")
        expected = forced_eos_expected(per_prompt_ids, eos_offsets, tokenizer)
        encoded = encode_generation_inputs(tokenizer, prompts)
        t0 = time.time()
        sequences = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=eos_id,
        )
        out = tokenizer.batch_decode(
            sequences[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        elapsed = time.time() - t0
        ok = all(e.strip() == g.strip() for e, g in zip(expected, out))
        detail = "" if ok else f"expected={expected!r} got={out!r}"
        print(f"  forced_eos:{case_id}: {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")
        return ok, detail
    finally:
        del model, ref_model
        _teardown()
