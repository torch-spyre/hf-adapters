# Granite 4.0 H prefill and decode on Spyre

The original scan issued 64 compiled calls per Mamba layer per prompt
chunk, including padding. Each call selected one projected row and
updated a chunk-sized output accumulator. For Granite 4.0 H 1B, that
meant 2,304 scan calls per chunk. The chunked SSD scan issues 36.
Single-token decode no longer needs selectors or an output accumulator.

## Prefill measurements

Granite 4.0 H 1B, batch size 1, BF16 model on one Spyre PF card,
torch-spyre `48459455`, PyTorch 2.14.1, Transformers 5.26.0.
Median warm first-token latency, including the LM head and token
selection but excluding model loading and generation setup:

| Input tokens | Padded tokens | Sequential (`c2701410`) | Chunked SSD (`25fa615b`) | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 64 | 662.1 ms | 73.9 ms | 9.0× |
| 64 | 64 | 663.2 ms | 73.9 ms | 9.0× |
| 128 | 128 | 1,375.8 ms | 144.1 ms | 9.5× |

Median next-token latency over the 36 warm decode steps was 48.8 ms
before and 51.4 ms after. All five greedy token IDs agreed between
versions on each run. This is a short latency probe, not a quality
or long-context evaluation.

The first 64-token request included compilation: first-token latency
was 46.1 s before and 54.4 s after, and the first decode step took
11.6 s and 12.0 s respectively. These are single observations in fresh
processes without clearing compiler caches. Compilation varies by run;
the warm results do not predict latency for a one-off request.

### Reproduce prefill

Run from each checkout with the same pod environment and the project
root on `PYTHONPATH`. Use the `Per-token` lines from `generate(timing=True)`.
Exclude the first 64-token and first 128-token runs, which introduce
new shapes. The 8-token prompt reuses the 64-token shape. This leaves
three samples per length and four decode steps per sample.

```python
import torch
from hf_adapters import AutoSpyreModelForCausalLM
from transformers import AutoTokenizer

name = "ibm-granite/granite-4.0-h-1b"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoSpyreModelForCausalLM.from_pretrained(name)
tokens = tokenizer(
    "The capital of France is Paris. " * 22, return_tensors="pt"
).input_ids
for n in (64, 64, 64, 64, 8, 8, 8, 128, 128, 128, 128):
    print("prompt", n, flush=True)
    ids = tokens[:, :n].contiguous()
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        min_new_tokens=5,
        max_new_tokens=5,
        timing=True,
    )
    print("tokens", out[0, n:].tolist(), flush=True)
```

## Decode measurements

On the same 1B checkpoint and hardware, the original decode path launched
three compiled graphs per Mamba layer and copied the two updated caches
outside the graphs. The fused path writes into the original cache tensors
inside the same graph as the projections, recurrent update and MLP.

| Decode implementation | Median warm latency per token | First decode step, including compilation |
|---|---:|---:|
| Separate graphs and eager copies (`25fa615b`) | 49.5 ms | 12.0 s |
| Fused graph, eager copies (experiment) | 42.9 ms | 32.4 s |
| Fused graph including cache writes | 39.4 ms | 26.0 s |

The median warm decode latency fell by 20%. The first decode step is a
single observation from a fresh process, not a controlled cold-cache
benchmark. Median warm first-token latency was 73.3 ms before and 73.6 ms
after. All runs produced the same 17 output token IDs.

A separate cProfile run over one warm prefill and eight decode steps
counted 1,766, 1,190 and 614 calls to `torch_spyre._C.launch_jobplan`,
respectively. Each change removes 72 launches per decode token across
the 36 Mamba layers. Profiling was disabled for the timings above.

### Reproduce decode

Use the same model and tokenizer as above. Discard the first request,
then pool the last 16 entries of each remaining `Per-token` line
(64 decode steps total). The first entry in each line is prefill.

```python
ids = tokenizer(
    "The first ten positive integers are 1, 2, 3,", return_tensors="pt"
).input_ids
for _ in range(5):
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        min_new_tokens=17,
        max_new_tokens=17,
        timing=True,
    )
    print(out[0, ids.size(1):].tolist())
```

## Graphs per generation

Granite 4.0 H 1B, batch 1, 64 input tokens and 17 greedy output tokens.
These are new Dynamo graphs in a fresh process. They include torch-spyre's
internal graphs for eager operations. Layers with the same structure share
graphs; a graph can launch many times and contain several device kernels.

| Operation | Prefill before | Prefill after | First decode before | First decode after |
|---|---:|---:|---:|---:|
| Embedding, scaling and query validity | 3 | 1 | 3 | 1 |
| Causal mask and embedding layout copy | 2 | 2 | 0 | 0 |
| Mamba projections, scan and MLP | 3 | 3 | 1 | 1 |
| Separate Mamba cache writes | 2 | 0 | 0 | 0 |
| Attention | 1 | 1 | 1 | 1 |
| Stock HF final RMSNorm | 8 | 1 | 8 | 1 |
| LM head | 1 | 1 | 1 | 1 |
| **Total** | **20** | **9** | **14** | **5** |

The baseline is `5d8399b7`. Of the original 24 eager graphs, only the
causal mask minimum and the layout copy remain. Decode steps after the
first, a second request and an 8-token prompt added no graphs. A 128-token
prompt added two: advancing the causal mask and handling a new input stride
in the embedding graph. The LM head sees different batch strides for the
last prefill row and the single decode row, even though both have shape
`[1, 1, 1536]`. Other batch sizes and cache extents can specialize again.

### Startup and kernel reuse

On torch-spyre `48459455` the persistent device kernel cache defaults to
off. To reuse device binaries across processes, set
`export SPYRE_KERNEL_CACHE=1` **before** starting Python, both when
populating the cache and on subsequent runs. Keep the same compiler cache
directory and toolchain. The adapter does not change this process-wide
setting.

| Configuration | First prefill | First decode | Warm prefill | Warm decode/token |
|---|---:|---:|---:|---:|
| Before, default | 50.3 s | 12.0 s | 71.6 ms | 38.8 ms |
| After, default | 53.5 s | 11.4 s | 66.8 ms | 38.2 ms |
| After, populated kernel cache | 20.1 s | 1.0 s | 66.6 ms | 38.2 ms |

Each row is one fresh process, excluding imports and model load, with
existing Inductor caches. The warm columns use the median of subsequent
64-token requests (one before, four after; 16 decode steps each). All 17
token IDs matched. These single startup observations vary with cache
contents and worker startup; reducing graph count alone did not reliably
reduce startup latency.

With a populated kernel cache, the first 64-token generation still traced
14 Dynamo graphs but the torch-spyre kernel registry reported 14 hits and
zero misses. PyTorch spent 15.3 s computing its source cache key. A later
128-token request missed on the mask advance and took 13.1 s for prefill
versus 129 ms on repeat. Warm up representative prompt and batch sizes
before timing steady-state generation.

### Reproduce graph counts

Run in a fresh process with the model and tokenizer from the prefill
example. The streamer first receives the prompt (before prefill), then
each generated token. Subtract successive counts to separate the phases.

```python
from torch._dynamo.utils import counters

class GraphCounts:
    def put(self, tokens):
        print("graphs", counters["stats"]["unique_graphs"])

    def end(self):
        pass

for n in (64, 64, 64, 64, 64, 8, 128, 128):
    steps = 17 if n == 64 else 5
    ids = tokens[:, :n].contiguous()
    model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        min_new_tokens=steps,
        max_new_tokens=steps,
        do_sample=False,
        streamer=GraphCounts(),
        timing=True,
    )
```
