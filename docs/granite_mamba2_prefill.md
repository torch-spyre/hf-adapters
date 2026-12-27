# Granite 4.0 H prefill on Spyre

The original scan issued 64 compiled calls per Mamba layer per prompt
chunk, including padding. Each call selected one projected row and
updated a chunk-sized output accumulator. For Granite 4.0 H 1B, that
meant 2,304 scan calls per chunk. The chunked SSD scan issues 36.
Single-token decode no longer needs selectors or an output accumulator.

## Measurements

Granite 4.0 H 1B, batch size 1, BF16 model on one Spyre PF card,
torch-spyre `48459455`, PyTorch 2.14.1, Transformers 5.26.0.
Median warm first-token latency, including the LM head and token
selection but excluding model loading and generation setup:

| Input tokens | Padded tokens | Sequential (`c2701410`) | Chunked SSD | Speedup |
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

## Reproduce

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
