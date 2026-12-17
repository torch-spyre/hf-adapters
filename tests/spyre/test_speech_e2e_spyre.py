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
E2E speech to text: the adapter on Spyre against stock HF on CPU.

For each ``SPEECH_TO_TEXT_MODELS`` entry, on each of the five ``SPEECH_CLIPS``
that the Parakeet suites also use (4.5 to 9.3 s of English):

* logits: stock greedy runs on CPU first; the adapter then runs on Spyre,
  teacher-forced on stock's tokens as in ``test_vlm_e2e_spyre``, and every
  step's logit vector must be within ``MIN_COSINE`` of stock's;
* transcripts: stock's must be within ``STOCK_MAX_WER`` of the clip's text, and
  the adapter's free-run transcripts, pooled over the clips, within ``MAX_WER``
  of stock's (``check_speech``).

The stock references are cached in ``HF_ADAPTERS_VLM_REF_CACHE``, like the VLM
ones. The encoder compiles once per 200-frame bucket: these clips use two.

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_speech_e2e_spyre.py
"""

import gc
import importlib
import os
import types

import pytest
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from hf_adapters.auto_spyre_model import dtype_for_model_path
from tests._ctc_helpers import check_speech, speech_samples
from tests._vision_helpers import (
    VLM_REFERENCE_CACHE_ENV,
    get_or_create_vlm_reference,
    resolve_model_revision,
    stock_vlm_reference,
)
from tests.conftest import load_ref_model
from tests.model_registry import (
    REMOTE_CODE_PATHS,
    SPEECH_TO_TEXT_MODELS,
    SPEECH_TO_TEXT_PATHS,
)
from tests.spyre.test_vlm_e2e_spyre import _adapter_teacher_forced_steps

pytestmark = pytest.mark.model_harness("speech")

ADAPTERS = {info["path"]: info["adapter"] for info in SPEECH_TO_TEXT_MODELS.values()}
PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."
# Enough for the longest clip's transcript (about 35 tokens).
MAX_NEW_TOKENS = 64
NUM_COMPARE_STEPS = 5
MIN_COSINE = 0.99
MAX_WER = 0.05


def _speech_batch(processor, audio) -> dict[str, torch.Tensor]:
    chat = [{"role": "user", "content": PROMPT}]
    text = processor.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    wav = torch.from_numpy(audio).reshape(1, -1)
    inputs = processor(text, wav, device="cpu", return_tensors="pt")
    return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}


@pytest.mark.parametrize("model_path", SPEECH_TO_TEXT_PATHS, ids=SPEECH_TO_TEXT_PATHS)
def test_speech_generate_spyre(model_path: str) -> None:
    trust_remote_code = model_path in REMOTE_CODE_PATHS
    adapter: types.ModuleType = importlib.import_module(
        "hf_adapters." + ADAPTERS[model_path].removesuffix(".py")
    )
    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    tokenizer = processor.tokenizer
    clips = speech_samples()
    batches = [_speech_batch(processor, audio) for _, audio, _ in clips]

    # Stock references first, on CPU, loading the stock model only on a cache miss.
    ref_model = None

    def _reference(batch):
        nonlocal ref_model
        if ref_model is None:
            ref_model = load_ref_model(
                model_path=model_path,
                adapter_mod=adapter,
                auto_model_cls=AutoModelForSpeechSeq2Seq,
                trust_remote_code=trust_remote_code,
            )
        return stock_vlm_reference(
            model=ref_model,
            processor=processor,
            batch=batch,
            max_new_tokens=MAX_NEW_TOKENS,
            num_compare_steps=NUM_COMPARE_STEPS,
        )

    references = []
    for (name, _, _), batch in zip(clips, batches, strict=True):
        reference, status = get_or_create_vlm_reference(
            cache_dir=os.environ.get(VLM_REFERENCE_CACHE_ENV) or None,
            model_path=model_path,
            model_revision=resolve_model_revision(model_path, trust_remote_code),
            model_dtype=dtype_for_model_path(
                model_path, target_device="cpu", trust_remote_code=trust_remote_code
            ),
            trust_remote_code=trust_remote_code,
            prompt=PROMPT,
            batch=batch,
            max_new_tokens=MAX_NEW_TOKENS,
            num_compare_steps=NUM_COMPARE_STEPS,
            compute=lambda b=batch: _reference(b),
        )
        print(f"[{name}] stock CPU reference: {status}")
        references.append(reference)
    del ref_model
    gc.collect()

    model = adapter.load_model(
        model_path,
        dtype=dtype_for_model_path(
            model_path, target_device="spyre", trust_remote_code=trust_remote_code
        ),
    )
    cosines, texts = [], []
    with torch.no_grad():
        for (name, _, _), batch, reference in zip(
            clips, batches, references, strict=True
        ):
            steps = _adapter_teacher_forced_steps(
                adapter, model, batch, reference.token_ids
            )
            for ref_logits, sp_logits in zip(reference.logits, steps, strict=True):
                n = min(ref_logits.shape[-1], sp_logits.shape[-1])
                cosines.append(
                    torch.nn.functional.cosine_similarity(
                        ref_logits[:n], sp_logits[:n], dim=-1
                    )
                )
            print(
                f"[{name}] per-step cosine: {[f'{c:.5f}' for c in cosines[-len(steps):]]}"
            )
            prompt_len = batch["input_ids"].shape[1]
            sequences = adapter.generate(
                model,
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                input_features=batch["input_features"],
                input_features_mask=batch["input_features_mask"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
            texts.append(
                tokenizer.decode(sequences[0, prompt_len:], skip_special_tokens=True)
            )
    del model
    gc.collect()

    # NaN logits give a NaN cosine, which fails check_speech's floors.
    check_speech(
        model_path,
        clips,
        [reference.text for reference in references],
        texts,
        torch.stack(cosines),
        mean_cosine=MIN_COSINE,
        min_cosine=MIN_COSINE,
        max_wer=MAX_WER,
    )
