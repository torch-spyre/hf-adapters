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
End-to-end CPU test for multimodal (image→text) VLM adapters' generate loop.

For each registered multimodal VLM adapter, follows the documented VLM usage
shape (processor → generate → decode) on CPU and compares the adapter's
generated text against stock's REAL ``model.generate(**inputs)``.

  test_vlm_generate[<key>]
    Runs the adapter's multimodal generate (image + prompt → autoregressive
    decode → decoded string) on a real hub sample image. Checks exact greedy
    output by default, or teacher-forced logit cosine when the registry sets
    ``cpu_vlm_logit_cosine`` for a checkpoint.

Parametrized off ``model_registry.VISION_PATHS`` (the multimodal two-tower
adapters that load both towers and run a full generate).

Marked ``slow``: loads the full VLM twice and runs an autoregressive decode on
CPU. Run with ``--run-slow``.

pytest -s -vvv tests/cpu/test_vlm_e2e_cpu.py -k granite-vision-4.1

"""

import gc
from typing import Any

import pytest
import torch
from transformers import AutoModelForImageTextToText, PreTrainedTokenizerBase
from transformers.generation import GenerateDecoderOnlyOutput, GenerationMixin

from hf_adapters import hf_common
from hf_adapters.auto_spyre_model import (
    IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
    AutoSpyreModelForImageTextToText,
)
from tests._vision_helpers import VLMReference, build_vlm_batch, stock_vlm_reference
from tests.conftest import (
    load_ref_model,
    resolve_adapter_module_for_test,
)
from tests.cpu.conftest import _set_rope_dtype, _unwrap_compiled_blocks
from tests.model_registry import REMOTE_CODE_PATHS, VISION_MODELS, VISION_PATHS

pytestmark = pytest.mark.model_harness("vision")

MAX_NEW_TOKENS: int = 16
NUM_COMPARE_STEPS: int = 5
PROMPT: str = "Briefly describe this image."
CPU_LOGIT_FLOORS: dict[str, float] = {
    entry["path"]: entry["cpu_vlm_logit_cosine"]
    for entry in VISION_MODELS.values()
    if "cpu_vlm_logit_cosine" in entry
}


def _assert_teacher_forced_logits(
    model: GenerationMixin,
    batch: dict[str, torch.Tensor],
    reference: VLMReference,
    floor: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare full logits on stock's prefixes instead of exact greedy wording."""
    tokens = iter(reference.token_ids)

    def force_token(
        logits: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full((logits.shape[0],), next(tokens), dtype=torch.long), logits

    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(hf_common, "select_next_token", force_token)
        result = model.generate(
            **batch,
            max_new_tokens=len(reference.token_ids),
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
    assert isinstance(result, GenerateDecoderOnlyOutput) and result.logits is not None
    for step, (actual, expected) in enumerate(
        zip(result.logits, reference.logits, strict=True)
    ):
        cosine = torch.nn.functional.cosine_similarity(
            actual[0], expected, dim=0
        ).item()
        print(f"  CPU teacher-forced step {step}: cosine {cosine:.6f}")
        assert cosine >= floor, f"step {step}: cosine {cosine:.6f} < {floor}"


@pytest.mark.parametrize("model_path", VISION_PATHS, ids=VISION_PATHS)
def test_vlm_generate(
    model_path: str, trust_remote_code: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hf_adapters.auto_spyre_model import dtype_for_model_path

    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter = resolve_adapter_module_for_test(
        model_path,
        mapping=IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
        trust_remote_code=trust_remote_code,
    )
    dtype = dtype_for_model_path(
        model_path, target_device="cpu", trust_remote_code=trust_remote_code
    )

    processor, batch = build_vlm_batch(
        model_path, PROMPT, trust_remote_code=trust_remote_code
    )
    batch["pixel_values"] = batch["pixel_values"].to(dtype)

    # --- Stock reference: the FULL model.generate() (real deepstack) ---
    # Run this before adapter preparation, which patches model classes globally.
    floor = CPU_LOGIT_FLOORS.get(model_path)
    ref_model = load_ref_model(
        model_path=model_path,
        adapter_mod=adapter,
        auto_model_cls=AutoModelForImageTextToText,
        trust_remote_code=trust_remote_code,
    )
    reference = stock_vlm_reference(
        ref_model,
        processor,
        batch,
        MAX_NEW_TOKENS,
        num_compare_steps=NUM_COMPARE_STEPS if floor is not None else 1,
    )
    del ref_model
    gc.collect()

    # --- Adapter generate (greedy) ---
    model = AutoSpyreModelForImageTextToText.from_pretrained(
        model_path, dtype=dtype, trust_remote_code=trust_remote_code
    )
    _set_rope_dtype(model, dtype)
    _unwrap_compiled_blocks(model)
    prompt_len = batch["input_ids"].shape[1]
    with torch.no_grad():
        adapter_sequences = model.generate(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            **batch,
        )
    tokenizer: PreTrainedTokenizerBase = getattr(processor, "tokenizer")
    adapter_text = tokenizer.decode(
        adapter_sequences[0, prompt_len:], skip_special_tokens=True
    )
    if floor is not None:
        _assert_teacher_forced_logits(model, batch, reference, floor, monkeypatch)
    del model
    gc.collect()

    # Print both captions so a human can eyeball the result (visible with -s).
    print(f"\n[{model_path} e2e] prompt: {PROMPT!r}")
    print(f"[{model_path} e2e] adapter: {adapter_text!r}")
    print(f"[{model_path} e2e] stock:   {reference.text!r}")

    if floor is None:
        assert adapter_text == reference.text, (
            f"adapter generate diverged from stock generate:\n"
            f"  adapter: {adapter_text!r}\n"
            f"  stock:   {reference.text!r}"
        )
    assert len(adapter_text) > 0, "adapter generated an empty string"
