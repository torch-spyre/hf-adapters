# Copyright 2026 The Torch-Spyre Authors.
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

"""Measure batch-one generation from fresh and reused Dynamo graphs on Spyre.

Run once per checkpoint in a fresh process. The streamer receives the input
prompt before prefill, followed by one CPU token per step. Timestamps exclude
model load and request setup, but include sampling and delivery to the CPU.
"""

import argparse
import json
from collections import Counter
from statistics import median
from time import perf_counter

from torch import ones_like
from torch._dynamo.utils import counters, get_compilation_metrics
from torch_spyre.execution.kernel_cache import get_kernel_registry
from transformers import AutoTokenizer

from hf_adapters import AutoSpyreModelForCausalLM


class StepTrace:
    def __init__(self):
        self.samples = []

    def put(self, value):
        self.samples.append((perf_counter(), counters["stats"]["unique_graphs"]))

    def end(self):
        pass

    def deltas(self):
        times, graphs = zip(*self.samples)
        return (
            [1000 * (b - a) for a, b in zip(times, times[1:])],
            [b - a for a, b in zip(graphs, graphs[1:])],
        )


def kernel_counts():
    entries = get_kernel_registry().all_entries().values()
    return [sum(e[key] for e in entries) for key in ("hit_count", "miss_count")]


def measure(model, ids):
    start = len(get_compilation_metrics())
    graphs_before = counters["stats"]["unique_graphs"]
    before = kernel_counts()
    trace = StepTrace()
    result = model.generate(
        input_ids=ids,
        attention_mask=ones_like(ids),
        do_sample=False,
        min_new_tokens=17,
        max_new_tokens=17,
        streamer=trace,
    )
    times, graphs = trace.deltas()
    if len(times) != 17:
        raise RuntimeError("Expected one prompt and 17 token callbacks")
    frames = get_compilation_metrics()[start:]
    hits, misses = (b - a for a, b in zip(before, kernel_counts()))
    return {
        "ms": times,
        "graphs": graphs,
        "total_graphs": counters["stats"]["unique_graphs"] - graphs_before,
        "frames": Counter(m.co_name for m in frames if m.graph_op_count),
        "kernel_hits": hits,
        "kernel_misses": misses,
        "tokens": result[0, ids.size(1) :].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoSpyreModelForCausalLM.from_pretrained(args.checkpoint)
    prompt = tokenizer(
        "The capital of France is Paris. " * 32, return_tensors="pt"
    ).input_ids
    for length in (64, 128):
        ids = prompt[:, :length].clone()
        if ids.size(1) != length:
            raise RuntimeError("Prompt is too short")
        first = measure(model, ids)
        print("FIRST", length, json.dumps(first), flush=True)
        warm = [measure(model, ids) for _ in range(4)]
        if not all(run["tokens"] == first["tokens"] for run in warm):
            raise RuntimeError("Greedy output changed between identical requests")
        summary = {
            "model": args.checkpoint,
            "length": length,
            "prefill_ms": median(run["ms"][0] for run in warm),
            "decode_ms": median(t for run in warm for t in run["ms"][1:]),
            "repeat_graphs": sum(run["total_graphs"] for run in warm),
            "repeat_kernel_misses": sum(run["kernel_misses"] for run in warm),
        }
        print("WARM", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
