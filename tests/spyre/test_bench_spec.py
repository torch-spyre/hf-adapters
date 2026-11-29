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

import json
import os
from enum import Enum
from pathlib import Path

import pytest
import yaml
from transformers import AutoTokenizer

from hf_adapters import AutoSpyreModel, AutoSpyreModelForCausalLM
from hf_adapters.auto_spyre_model import resolve_adapter_module
from hf_adapters.bench_spec import bench_encoder
from hf_adapters.hf_common import prefill_embed, prefill_encoder
from tests.conftest import encode_generation_inputs


class ModelKind(str, Enum):
    CAUSAL = "causal"  # generate(): prefill + decode loop
    ENCODER = "encoder"  # BERT-style, prefill_encoder
    EMBEDDER = "embedder"  # decoder backbone used for embeddings, prefill_embed


MODELS = [
    ("ibm-granite/granite-4.2-8b", "prefill", None),
    ("ibm-granite/granite-4.2-8b", "decode", None),
    ("BAAI/bge-base-en-v1.5", "prefill", None),
    ("Qwen/Qwen3-Embedding-0.6B", "prefill", ModelKind.EMBEDDER),
]


def model_kind(adapter_module, auto_cls=None) -> ModelKind:
    if getattr(adapter_module, "_is_encoder_only", False):
        return ModelKind.ENCODER
    if auto_cls is not None and auto_cls.__name__ == "AutoSpyreModelForCausalLM":
        return ModelKind.CAUSAL
    return (
        ModelKind.EMBEDDER
        if not hasattr(adapter_module, "generate")
        and not hasattr(adapter_module, "_run_forward")
        else ModelKind.CAUSAL
    )


def prepare_prompts(tokenizer, batch_size, seq_len):
    print("generating prompt")
    base_prompt = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome."
    tokens = tokenizer.encode(base_prompt, add_special_tokens=False)
    repeats = max(1, seq_len // len(tokens))
    long_prompt = " ".join([base_prompt] * repeats)

    prompt = [long_prompt] * batch_size

    print(f"\n prepared {batch_size} prompts")
    print(f" Target Length {seq_len} Tokens")

    return prompt


@pytest.mark.parametrize("model_path,phase,kind", MODELS)
def test_bench_spec(model_path, phase, kind, monkeypatch):
    MODEL = model_path
    PHASE = phase
    adapter_module = resolve_adapter_module(MODEL)
    KIND = kind or model_kind(adapter_module)
    if KIND is not ModelKind.CAUSAL:
        PHASE = "prefill"
    OUT = (
        Path(os.environ.get("BENCH_OUT", "./bench_out")).resolve() / model_path / PHASE
    )
    OUT.mkdir(parents=True, exist_ok=True)
    spec = {
        "version": 1,
        "phase": PHASE,
        "warmup": 1,
        "iters": 5,
        "max_new_tokens": 5,  # only used by full_model
        "trace_dir": str(OUT / "traces"),
        "profile_memory": False,
        "result_file": str(OUT / "result.json"),
    }
    spec_path = OUT / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec))
    monkeypatch.setenv("SPYRE_BENCH_SPEC", str(spec_path))

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("model kind : ", KIND.value)

    if KIND is ModelKind.CAUSAL:
        model = AutoSpyreModelForCausalLM.from_pretrained(MODEL)
        prompts = prepare_prompts(tok, 1, 512)
        enc = encode_generation_inputs(tok, prompts)
        model.generate(**enc, max_new_tokens=5, do_sample=False)
    else:
        # prefill drivers expect right-padded CPU inputs
        tok.padding_side = "right"
        model = AutoSpyreModel.from_pretrained(MODEL)
        run_fwd = adapter_module._run_backbone_forward
        if KIND is ModelKind.ENCODER:
            prompts = prepare_prompts(tok, 2, 512)
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            bench_encoder(
                lambda: prefill_encoder(
                    run_fwd,
                    model,
                    enc["input_ids"],
                    enc["attention_mask"],
                    token_type_ids=enc.get("token_type_ids"),
                )
            )
        else:
            prompts = prepare_prompts(tok, 2, 512)
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            bench_encoder(
                lambda: prefill_embed(
                    run_fwd,
                    model,
                    enc["input_ids"],
                    enc["attention_mask"],
                )
            )
    print("result : ", spec["result_file"])
    print("traces : ", spec["trace_dir"])

    result = json.loads(Path(spec["result_file"]).read_text())
    assert len(result["stages"]["measured"]["samples_ms"]) == spec["iters"]
