# Nemotron-H generation and embeddings on Spyre

Run each checkpoint in a fresh process on one Spyre PF card, with the
project root on `PYTHONPATH`. For example:

```bash
SPYRE_KERNEL_CACHE=1 python scripts/bench_spyre_graphs.py nvidia/Nemotron-H-4B-Instruct-128K
```

These measurements use BF16 weights, torch-spyre `48459455`, PyTorch
2.14.1 and Transformers 5.26.0. Each batch-one request generates 17 greedy
tokens. The streamer measures from prompt submission to receipt of the
first CPU token, then between successive CPU tokens. This includes token
selection and excludes model loading and request setup. Each prompt length
runs once, then four more times to measure the median prefill (4 samples)
and decode (64 samples). The script checks for identical tokens on repeats.

## Graphs and cache reuse

Dynamo's unique graph count measures new graphs, not executions or device
kernel builds. The Spyre kernel registry counts device cache hits and misses
separately. The cache was enabled and was not cleared between runs.

On both original Nemotron-H models, the first 64-token request generated
**18 graphs** (10 during prefill, 8 on the first decode step). None of the
remaining 15 decode steps generated a graph. The first 128-token request in
the same process added two prefill graphs: preparing the sliced input and
advancing the attention mask. Both runs reused the compiled 64-token scan.
The four repeats per length added no graphs or device cache misses.

The first 18 graphs include one each for the chunk scan and single-token
recurrence, plus prefill and decode versions of input preparation, Mamba
projection, Mamba output, attention, MLP, final norm, LM head and an eager
operator wrapper. These are shared across layers.

## Latency

The original two checkpoints at `a85aead4` had 18 device cache hits and
no misses at 64 tokens, then two hits and no misses at 128. First-use
times are single observations and include tracing even on cache hits.

| Checkpoint | Input | First prefill (ms) | First decode step (ms) | Warm prefill (ms) | Warm decode (ms/token) |
|---|---:|---:|---:|---:|---:|
| Nemotron-H 4B Instruct 128K | 64 | 17,657 | 1,315 | 775.4 | 85.8 |
| Nemotron-H 4B Instruct 128K | 128 | 2,406 | 87 | 1,542.0 | 85.9 |
| Nemotron-H 8B Base 8K | 64 | 25,065 | 1,493 | 913.9 | 157.2 |
| Nemotron-H 8B Base 8K | 128 | 6,341 | 155 | 1,815.5 | 157.0 |

The two Nano checkpoints padded to 128 channels per head added one eager
layout conversion graph during prefill. On the first 64-token generation
that gave **19 graphs** (11 prefill, 8 decode), with 5 kernel hits and
14 misses per model. At 128 tokens both added two graphs, one hit and
one miss. Repeats showed no new graphs or cache misses.

| Checkpoint | Input | First prefill (ms) | First decode step (ms) | Warm prefill (ms) | Warm decode (ms/token) |
|---|---:|---:|---:|---:|---:|
| NVIDIA-Nemotron-3-Nano-4B-BF16 | 64 | 58,230 | 24,185 | 1,311.8 | 97.0 |
| NVIDIA-Nemotron-3-Nano-4B-BF16 | 128 | 3,613 | 99 | 2,617.4 | 97.9 |
| NVIDIA-Nemotron-Nano-9B-v2 | 64 | 48,468 | 25,228 | 1,022.9 | 206.0 |
| NVIDIA-Nemotron-Nano-9B-v2 | 128 | 3,077 | 207 | 2,033.5 | 206.0 |

### Reusing the device cache in a fresh process

Rerunning each Nano checkpoint in a new Python process still traced 19
graphs, then two more at 128 tokens. The registry reported 19 hits, then
two hits, with zero misses. All 17 tokens matched the earlier run at each
length. The kernel cache helps first use but does not eliminate tracing.

| Checkpoint | Input | First prefill (ms) | First decode step (ms) | Warm prefill (ms) | Warm decode (ms/token) |
|---|---:|---:|---:|---:|---:|
| Nano 4B | 64 | 21,021 | 1,201 | 1,312.9 | 97.2 |
| Nano 4B | 128 | 2,801 | 107 | 2,620.0 | 98.0 |
| Nano 9B v2 | 64 | 19,322 | 1,249 | 1,022.2 | 205.3 |
| Nano 9B v2 | 128 | 2,194 | 209 | 2,036.6 | 205.9 |

## Where prefill time goes

In a separate instrumented 64-token prefill on Nemotron-H 4B Instruct,
synchronizing around each compiled block gave 698.5 ms across 24 Mamba
scans (29.1 ms per scan). For comparison the unsynchronized warm
first-token median was 775.4 ms. Synchronization adds overhead; the
instrumented times are useful for locating the bottleneck, not as a
breakdown that sums to the uninstrumented measurement.

A separate single-layer probe used a captured projection and mask from
generation. It started each variant with empty state, then ran 12
successive chunks with the same inputs, timing with device synchronization.
Median time over the last ten chunks was 29.4 ms with grouped B/C and
29.1 ms when explicitly repeating B/C for every head. The small difference
in this single run did not justify the extra copies. Flattening heads
into the state read instead took 30.3 ms and changed the final output;
the analogous update failed Spyre's batch matmul layout check.

## Lumi-Embed 4B (text embeddings)

[Lumi-Embed](https://huggingface.co/henriquegalvao/lumi-4b-embedding)
uses the bare Nemotron-H backbone. We tested both the default long-context
weights (`main`, `3da84ba`) and the earlier short-context weights
(`lumi-emb`, `0374cad`). They count as one model ID in the registry.
Use a local snapshot directory for a non-default revision so the tokenizer,
pooling modules and backbone all load the same revision.

```bash
SPYRE_KERNEL_CACHE=1 python scripts/bench_lumi_embed.py henriquegalvao/lumi-4b-embedding
```

On the same card and software stack, using Sentence Transformers 6.2.0 and
BF16, each run encodes one Portuguese query with the published instruction
and two documents. The tokenizer appends `</s>` (ID 2). The benchmark
checks the 3,136-dimensional sentence vector against the L2-normalized last
valid token and compares against stock CPU Sentence Transformers. Both
devices ranked the Brasília passage above the water passage in every batch.
This is a ranking smoke check, not a retrieval quality evaluation.

| Revision | Real tokens per row | Min sentence cosine | First call (ms) | Warm batch (ms) | Texts/s | Real tokens/s | New graphs | Kernel hits / misses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lumi-emb | 28, 9, 14 | 0.99985 | 13,051 | 197.0 | 15.23 | 259 | 9 | 9 / 0 |
| lumi-emb | 28, 89, 14 | 0.99988 | 11,939 | 385.6 | 7.78 | 340 | 2 | 0 / 2 |
| main | 28, 9, 14 | 0.99982 | 14,397 | 196.5 | 15.27 | 260 | 9 | 9 / 0 |
| main | 28, 89, 14 | 0.99984 | 448 | 382.5 | 7.84 | 342 | 2 | 2 / 0 |

Each revision ran in a fresh process, one chunk then two. The short
revision ran first and populated the two missing kernel entries. The
warm median covers three repeated `encode(output_value=None)` calls,
including tokenization, transfer of token vectors to CPU, pooling and
normalization, excluding model loading. Repeats added zero graphs or
kernel misses. Token throughput excludes padding.

A separate fresh process using `--extended` on `main` encoded the
same 28-token query alone, then a three-row batch with a document
spanning nine chunks and crossing the 512-token KV boundary:

| Real tokens per row | Min sentence cosine | First call (ms) | Warm batch (ms) | Texts/s | Real tokens/s | New graphs | Kernel hits / misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28 | 0.99982 | 28,975 | 1,314.9 | 0.76 | 21 | 10 | 10 / 0 |
| 28, 549, 14 | 0.99983 | 38,624 | 1,794.5 | 1.67 | 329 | 11 | 6 / 5 |

The second request changed both batch size and cache length. Repeats
added no graphs or kernel misses. The single-query path was slower than
the whole short batch even when warm; the cause is unresolved. For the
549-token document the CPU and Spyre query scores were 0.47610 and
0.47597. These checks do not establish accuracy at the model's full 8K
training length.
