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
Multi-batch generate() test: verify that ``hf_common.generate()`` produces
correct per-sequence outputs when called with batch_size > 1.

For each registered model, ``test_multibatch[<key>]`` runs the same prompts
through stock HF ``generate(do_sample=False)`` per-prompt, then through the
adapter's batched ``generate()``, and asserts the decoded text matches.

DEVICE='cpu' patching of ``hf_common`` happens once in ``tests/conftest.py``;
this file is plain pytest.
"""

import gc
import sys

import pytest

from hf_adapters.hf_common import load_tokenizer_common
from tests.conftest import (
    encode_generation_inputs,
    load_ref_model,
    resolve_adapter_module_for_test,
)
from tests.cpu._generate_helpers import (
    MAX_NEW_TOKENS,
    PROMPTS,
    hf_reference_outputs,
)
from tests.cpu.conftest import _set_rope_dtype, _unwrap_compiled_blocks
from tests.model_registry import (
    CAUSAL_PATHS,
    NON_BLOCKING_CAUSAL_MODELS,
    REMOTE_CODE_PATHS,
    xfail_non_blocking,
)

pytestmark = pytest.mark.model_harness("causal")


@pytest.mark.parametrize(
    "model_path", xfail_non_blocking(CAUSAL_PATHS, table=NON_BLOCKING_CAUSAL_MODELS)
)
def test_multibatch(model_path: str, trust_remote_code: bool | None) -> None:
    from hf_adapters.auto_spyre_model import dtype_for_model_path

    hf_common_mod = sys.modules["hf_adapters.hf_common"]
    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter_mod = resolve_adapter_module_for_test(
        model_path, trust_remote_code=trust_remote_code
    )

    tokenizer = load_tokenizer_common(
        model_path, adapter_module=adapter_mod, trust_remote_code=trust_remote_code
    )

    # HF reference (per-prompt, BEFORE patching for cleanliness)
    model = load_ref_model(model_path, adapter_mod, trust_remote_code=trust_remote_code)
    hf_outputs = hf_reference_outputs(model, tokenizer, PROMPTS, MAX_NEW_TOKENS)
    if adapter_mod.__name__.endswith("hf_qwen4_moe"):
        import torch

        native_inputs: dict[str, torch.Tensor] = encode_generation_inputs(
            tokenizer, PROMPTS
        )
        with torch.no_grad():
            native_batch: torch.Tensor = model.generate(
                **native_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        native_texts: list[str] = tokenizer.batch_decode(
            native_batch[:, native_inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        print(f"Qwen4 native individual: {hf_outputs!r}", flush=True)
        print(f"Qwen4 native batch: {native_texts!r}", flush=True)
        native_padding: int = 64 - native_inputs["input_ids"].shape[1]
        native_pad_id: int | None = tokenizer.pad_token_id
        assert native_pad_id is not None
        native_inputs["input_ids"] = torch.nn.functional.pad(
            native_inputs["input_ids"], (native_padding, 0), value=native_pad_id
        )
        native_inputs["attention_mask"] = torch.nn.functional.pad(
            native_inputs["attention_mask"], (native_padding, 0)
        )
        with torch.no_grad():
            native_padded_batch: torch.Tensor = model.generate(
                **native_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        padded_native_texts: list[str] = tokenizer.batch_decode(
            native_padded_batch[:, native_inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        print(f"Qwen4 native batch padded to 64: {padded_native_texts!r}", flush=True)
    del model
    gc.collect()

    # Adapter batched generate
    encoded = encode_generation_inputs(tokenizer, PROMPTS)
    model = load_ref_model(model_path, adapter_mod, trust_remote_code=trust_remote_code)
    adapter_mod.prepare_for_spyre(model)
    _unwrap_compiled_blocks(model)
    dtype = dtype_for_model_path(
        model_path,
        target_device="cpu",
        trust_remote_code=trust_remote_code,
    )
    _set_rope_dtype(model, dtype)
    sequences = hf_common_mod.generate(
        adapter_mod._run_forward,
        model,
        **encoded,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )
    adapter_outputs = tokenizer.batch_decode(
        sequences[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
    )
    del model
    gc.collect()

    for i, (prompt, hf_out, adapter_out) in enumerate(
        zip(PROMPTS, hf_outputs, adapter_outputs)
    ):
        assert (
            hf_out.strip() == adapter_out.strip()
        ), f"prompt[{i}] {prompt!r}: HF {hf_out!r} != adapter {adapter_out!r}"
