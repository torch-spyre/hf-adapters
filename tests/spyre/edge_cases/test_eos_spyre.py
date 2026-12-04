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

"""Spyre edge cases for EOS-token handling in generation."""

import time

import pytest
import torch

from hf_adapters.hf_common import encode_prompts
from tests._generate_edge_case_helpers import (
    hf_reference_outputs,
    make_prompt_with_eos_inside,
    make_prompts,
)
from tests.conftest import encode_generation_inputs
from tests.model_registry import (
    CAUSAL_PATHS,
    NON_BLOCKING_CAUSAL_EDGE_MODELS,
    xfail_non_blocking,
)
from tests.spyre.edge_cases._shared import _setup, _teardown, run_eos_case

pytestmark = pytest.mark.model_harness("causal_edge")

# Same table as the --model-path override in tests/conftest.py, for plain runs.
EDGE_PATHS = xfail_non_blocking(CAUSAL_PATHS, table=NON_BLOCKING_CAUSAL_EDGE_MODELS)


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_eos_first_of_second_block_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_eos_case(
        model_path, "eos_first_of_second_block", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_eos_first_token_spyre(model_path: str, trust_remote_code: bool | None) -> None:
    ok, detail = run_eos_case(
        model_path, "eos_first_token", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_eos_inside_prompt_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    info, tokenizer, ref_model, model = _setup(
        model_path, need_ref=True, trust_remote_code=trust_remote_code
    )
    try:
        if tokenizer.eos_token_id is None:
            pytest.skip("tokenizer has no eos_token_id")
        eos_in_prompt = make_prompt_with_eos_inside(
            tokenizer, tokenizer.eos_token_id, target_tokens=12
        )
        eos_in_prompt_max_new = 64 + 8
        eos_in_prompt_refs = hf_reference_outputs(
            ref_model, tokenizer, [eos_in_prompt], eos_in_prompt_max_new
        )
        encoded = encode_generation_inputs(tokenizer, [eos_in_prompt])
        t0 = time.time()
        out = model.generate(
            **encoded,
            max_new_tokens=eos_in_prompt_max_new,
            do_sample=False,
        )
        spyre_output = tokenizer.decode(
            out[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        elapsed = time.time() - t0
        ok = eos_in_prompt_refs[0].strip() == spyre_output.strip()
        detail = "" if ok else f"hf={eos_in_prompt_refs!r} spyre={out!r}"
        print(f"  eos_inside_prompt: {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")
        assert ok, detail
    finally:
        del model, ref_model
        _teardown()


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_eos_mid_block_spyre(model_path: str, trust_remote_code: bool | None) -> None:
    ok, detail = run_eos_case(
        model_path, "eos_mid_block", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_eos_on_last_step_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_eos_case(
        model_path, "eos_on_last_step", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_no_eos_runs_full_budget_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    info, tokenizer, ref_model, model = _setup(
        model_path, need_ref=True, trust_remote_code=trust_remote_code
    )
    try:
        no_eos_prompts = make_prompts(tokenizer, [5, 12])
        no_eos_max_new = 64 + 7
        no_eos_refs = []
        for prompt in no_eos_prompts:
            encoded = encode_prompts(tokenizer, prompt)
            with torch.no_grad():
                out = ref_model.generate(
                    **encoded,
                    max_new_tokens=no_eos_max_new,
                    do_sample=False,
                    eos_token_id=None,
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id
                    ),
                )
            new_ids = out[0][encoded["input_ids"].shape[1] :]
            no_eos_refs.append(tokenizer.decode(new_ids, skip_special_tokens=True))
        encoded = encode_generation_inputs(tokenizer, no_eos_prompts)
        t0 = time.time()
        out = model.generate(
            **encoded,
            max_new_tokens=no_eos_max_new,
            do_sample=False,
            eos_token_id=None,
        )
        spyre_outputs = tokenizer.batch_decode(
            out[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        elapsed = time.time() - t0
        ok = all(hf.strip() == sp.strip() for hf, sp in zip(no_eos_refs, spyre_outputs))
        detail = "" if ok else f"hf={no_eos_refs!r} spyre={out!r}"
        print(f"  no_eos_runs_full_budget: {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")
        assert ok, detail
    finally:
        del model, ref_model
        _teardown()
