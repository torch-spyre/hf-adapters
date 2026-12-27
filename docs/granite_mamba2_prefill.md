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
