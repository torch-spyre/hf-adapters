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

"""Exercise Granite's generation prefill-to-decode handoff on Spyre."""

import os

import pytest
import torch


@pytest.mark.requires_spyre
def test_granite_compact_prefill_with_large_decode_capacity(monkeypatch):
    from torch_spyre.streams import synchronize
    from transformers import AutoTokenizer

    from hf_adapters import AutoSpyreModelForCausalLM, hf_common, hf_granite

    model_path = os.environ.get(
        "SPYRE_GRANITE_TEST_MODEL", "ibm-granite/granite-3.3-8b-instruct"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoSpyreModelForCausalLM.from_pretrained(model_path, dtype=torch.float16)
    inputs = tokenizer(
        "Explain how tides change during a lunar cycle. " * 16,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )
    assert inputs.input_ids.shape == (1, 64)

    calls = []
    allocated = []
    original_prefill_cache_inputs = hf_common._prefill_cache_inputs

    def record_prefill_cache_inputs(caches, prefill_kv_len, chunked_prefill):
        allocated.append((caches[0].shape[2], prefill_kv_len))
        return original_prefill_cache_inputs(caches, prefill_kv_len, chunked_prefill)

    monkeypatch.setattr(hf_common, "_prefill_cache_inputs", record_prefill_cache_inputs)
    backbone = hf_granite._run_backbone_forward

    def record_backbone(
        model, input_ids, positions, mask, keys, values, *args, **kwargs
    ):
        calls.append((input_ids.shape[1], mask.shape[-1], keys[0].shape[2]))
        return backbone(
            model, input_ids, positions, mask, keys, values, *args, **kwargs
        )

    monkeypatch.setattr(hf_granite, "_run_backbone_forward", record_backbone)

    class FirstDecodeDoneError(Exception):
        pass

    class Recorder:
        def __init__(self):
            self.tokens = []

        def put(self, value):
            self.tokens.append(value)
            # .generate streams the input, then the prefill-selected token and
            # the token selected by the first decode call. Do not reduce the
            # generation budget to two, because capacity drives this regression.
            if len(self.tokens) == 3:
                raise FirstDecodeDoneError

        def end(self):
            pass

    def run(**options):
        calls.clear()
        allocated.clear()
        recorder = Recorder()
        with pytest.raises(FirstDecodeDoneError):
            model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                eos_token_id=None,
                streamer=recorder,
                **options,
            )
        synchronize()
        assert allocated == [(1536, 512), (1536, 512)]
        assert calls == [(64, 512, 512), (1, 1536, 1536)]
        return torch.cat(recorder.tokens[1:])

    actual = run()
    expected = run(prefill_chunk_size=64)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
