# FP8 checkpoints on Spyre

Use `weight_only` to reduce resident card memory. Keep the default `dequantize`
if memory is not a constraint. Both modes run matrix multiplications in bf16;
neither requires FP8 compute support.

## Quick start

```python
from hf_adapters import AutoSpyreModelForCausalLM
from transformers import AutoTokenizer

checkpoint = "Qwen/Qwen3-0.6B-FP8"
model = AutoSpyreModelForCausalLM.from_pretrained(checkpoint, fp8_mode="weight_only")
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
inputs = tokenizer("The capital of France is", return_tensors="pt")
sequences = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tokenizer.decode(sequences[0], skip_special_tokens=True))
```

## Supported checkpoint formats

The loader reads `quantization_config.quant_method` from the checkpoint config,
not the model name. Unquantized checkpoints ignore the selected FP8 mode, and so do
MXFP4 checkpoints (such as `openai/gpt-oss-20b`), which Transformers dequantizes itself.

| `quant_method` | Format | Tested weight scales |
|---|---|---|
| `fp8` | Transformers FineGrainedFP8 | 128×128 blocks |
| `compressed-tensors` | Float-8 weights in every config group | Per-tensor or per-channel |

For `compressed-tensors`, install the optional dependency before loading:

```bash
pip install 'hf-adapters-spyre[fp8]'
```

Activations stay in bf16. The loader ignores static activation scales.
Custom formats such as Laya's separate `fp8_scales.json` are not supported.

## Choosing a mode

| `fp8_mode` | How Spyre stores and uses eligible weights |
|---|---|
| `dequantize` (default) | Expand weights to bf16 during loading and keep them in bf16. |
| `weight_only` | Keep FP8 weights and fp16 scales on the card. Convert weights to bf16 inside the compiled forward pass. |

An explicit `fp8_mode` argument to `from_pretrained` overrides the
`HF_ADAPTERS_FP8_MODE` environment variable. To change the default for a process,
set `HF_ADAPTERS_FP8_MODE=weight_only`. The pytest option `--fp8-mode` sets
the variable for the test run and its subprocesses.

`weight_only` replaces layers after loading, so budget for the initial bf16
load even if the final model is smaller. Use `dequantize` with `direct_to_device`.

## Model coverage

These checkpoints were exercised in both modes. Coverage applies to the listed
configurations, not every checkpoint in each model family.

| Workload | Checkpoint | What was verified |
|---|---|---|
| Dense and tensor parallel | `Qwen/Qwen3-0.6B-FP8`, `RedHatAI/Qwen3-0.6B-FP8-dynamic` | Block and per-channel scales on one and two cards |
| Dense and tensor parallel | `RedHatAI/Llama-3.2-1B-Instruct-FP8` and its `-dynamic` variant | Per-tensor and per-channel scales on one and two cards |
| Mixture of experts (MoE) | `nm-testing/OLMoE-1B-7B-0924-Instruct-FP8` | FP8 expert weights in `weight_only`; identical greedy tokens across modes |
| Vision-language | `mistralai/Ministral-3-3B-Instruct-2512` | All five images passed. In `weight_only`, 182 text projections use FP8; the vision tower, projector and output head stay in bf16. |
| Decision | `vllm-sr/d3.1-nano-FP8` | All three answer types matched CPU. `weight_only` stores 120 linear layers in FP8 and reduces resident memory from 3.78 to 2.71 GB. |

## Performance on Spyre

Each pair shows **`dequantize` → `weight_only`** for the same FP8 checkpoint.
Memory is resident card memory after loading, not peak host or card memory.

### Dense models, one card

| Checkpoint | Resident (GB) | Fast prefill (ms) | Fast decode (ms/token) | All-step decode (ms/token) |
|---|---:|---:|---:|---:|
| Llama 3.2 1B FP8-dynamic | 3.10 → 2.04 | 26.7 → 25.4 | 23.4 → 18.1 | 51.1 → 51.3 |
| Qwen3 0.6B FP8 | 1.40 → 1.04 | 17.1 → 22.8 | 12.9 → 12.9 | 50.5 → 50.2 |
| Qwen3 0.6B FP8-dynamic | 1.40 → 0.99 | — | 13.2 → 13.1 | 51.6 → 48.7 |

`weight_only` saved 26–34% of resident memory. Llama's fast decode steps took
23% less time, but host and runtime overhead erased that gain across all steps.
Qwen3 with block scales took 33% longer on fast prefills.

Each mode ran in three fresh processes, each with a warm-up and five generations
of 32 greedy decode steps. Values average the per-process medians. Fast timings
include only samples within 1.5× of the fastest; all-step decode includes slow
steps too. One Qwen3 FP8-dynamic process had no fast prefill, so the table omits
that comparison.

### Tensor parallelism, two cards

Use `tp_plan="auto"` with one rank per card. Each rank loads its own weight and
scale shards. Both modes matched the single-card `dequantize` greedy tokens.

| Checkpoint | Resident per rank (GB) |
|---|---:|
| Qwen3 0.6B FP8 | 0.99 → 0.82 |
| Qwen3 0.6B FP8-dynamic | 0.99 → 0.79 |
| Llama 3.2 1B FP8 and FP8-dynamic | 2.04 → 1.51 |

### OLMoE, one card

| Resident (GB) | Prefill (ms) | Median fast decode (ms/token) |
|---:|---:|---:|
| 12.89 → 6.65 | 857–865 → 463–466 | 55.2–55.3 → 77.2–78.8 |

Across three runs after warm-up (32 greedy decode steps each), `weight_only`
saved 48% of resident memory and cut prefill time by 46%, but fast decode took
1.4× as long. Prefer `dequantize` for decode latency if the model fits.

Gemma 4 MoE and Qwen3.5 MoE keep experts in bf16. Chunked decode
(`decode_chunks > 1`) and block-scaled experts also fall back to bf16 experts.
These fallbacks have not been validated on Spyre. Expert parallelism and
tensor-parallel sharding of FP8 experts are unsupported.

## Numerical accuracy

The drift test separates **device error** (CPU vs. Spyre, same checkpoint)
from **quantization error** (bf16 sibling on CPU vs. FP8 at prefill). The KL
limits are 0.01 and 0.05 nats, respectively. The table reports maximum device
KL over prefill and four decode steps. Lower is better.

| Checkpoint | `dequantize` | `weight_only` |
|---|---:|---:|
| Qwen3 0.6B FP8 | 2.4e-5 | 8.9e-5 |
| Qwen3 0.6B FP8-dynamic | 1.5e-5 | 5.1e-6 |
| Llama 3.2 1B FP8 | 8.9e-4 | 4.9e-5 |
| Llama 3.2 1B FP8-dynamic | 2.2e-5 | 1.2e-4 |
| OLMoE 1B-7B FP8 | **0.01354** | 0.0046 |

**Known exception:** OLMoE `dequantize` exceeded the device KL limit at prefill
on one Spyre runtime image despite matching greedy tokens. The result reproduced
on that image; `weight_only` passed. Token agreement alone does not establish
that logits are within tolerance.

## Running the tests

From the repository root, run the CPU tests, the single-card regression suite
(both modes and drift checks), the two-card TP test, or the decision test:

```bash
python -m pytest -q tests/cpu/test_fp8_*.py
make fp8-regression-tests
SPYRE_DEVICES=0,1 torchrun --nproc-per-node=2 -m pytest -q tests/spyre/test_tp_fp8_spyre.py
python -m pytest -q tests/spyre/test_e2e_decision_compare_spyre.py --model-path vllm-sr/d3.1-nano-FP8 --fp8-mode weight_only
```

For implementation details, see [FP8 checkpoints in the architecture guide](../ARCHITECTURE.md#fp8-checkpoints).
