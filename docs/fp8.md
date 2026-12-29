# FP8 checkpoints on Spyre

FP8 checkpoints load like any other checkpoint. There is no option to set:
the loader reads the checkpoint's `quantization_config`, expands the FP8
weights to bf16 (or the requested `dtype`) while loading, and the adapter then
runs an ordinary bf16 model. No FP8 compute support is needed on the card.

## Quick start

```python
from hf_adapters import AutoSpyreModelForCausalLM
from transformers import AutoTokenizer

checkpoint = "Qwen/Qwen3-0.6B-FP8"
model = AutoSpyreModelForCausalLM.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
inputs = tokenizer("The capital of France is", return_tensors="pt")
sequences = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tokenizer.decode(sequences[0], skip_special_tokens=True))
```

## Supported checkpoint formats

The loader reads `quantization_config.quant_method` from the checkpoint config,
not the model name. MXFP4 checkpoints (such as `openai/gpt-oss-20b`) keep
loading as before: Transformers dequantizes them itself.

| `quant_method` | Format | Tested weight scales |
|---|---|---|
| `fp8` | Transformers FineGrainedFP8 | 128×128 blocks |
| `compressed-tensors` | Float-8 weights in every config group | Per-tensor or per-channel |

Transformers already dequantizes FineGrainedFP8 on a host without a GPU. The
compressed-tensors format is new: by default Transformers keeps those weights
compressed, and the FP8 tensors fail when they are copied to the card. The
loader asks for dequantization explicitly. Install the optional dependency
first:

```bash
pip install 'hf-adapters-spyre[fp8]'
```

Activations stay in bf16. The loader ignores static activation scales.
Other quantization methods (GPTQ, AWQ, bitsandbytes, NVFP4, integer
compressed-tensors schemes, ...) are rejected with `SpyreUnsupportedModelError`.
Custom formats such as Laya's separate `fp8_scales.json` are not supported.

## Model coverage

Coverage applies to the listed configurations, not every checkpoint in each
model family.

| Workload | Checkpoint | What was verified |
|---|---|---|
| Dense and tensor parallel | `Qwen/Qwen3-0.6B-FP8`, `RedHatAI/Qwen3-0.6B-FP8-dynamic` | Block and per-channel scales on one and two cards |
| Dense and tensor parallel | `RedHatAI/Llama-3.2-1B-Instruct-FP8` and its `-dynamic` variant | Per-tensor and per-channel scales on one and two cards |
| Dense | `ibm-granite/granite-3.3-8b-instruct-FP8`, Granite 4.1 3B / 8B / 30B FP8 | Same greedy tokens as the bf16 sibling |
| Mixture of experts (MoE) | `nm-testing/OLMoE-1B-7B-0924-Instruct-FP8` | Greedy tokens match CPU |
| Vision-language | `mistralai/Ministral-3-3B-Instruct-2512`, Ministral-3 14B | All five images passed; same tokens as before |
| Decision | `vllm-sr/d3.1-nano-FP8` | All three answer types matched CPU |
| Embedding | `shadowrock-io/Harrier-OSS-v1-0.6B-Community-FP8`, `jakejb53/Qwen3-Embedding-8B-FP8`, `alexliap/Qwen3-Embedding-8B-FP8-DYNAMIC` | Sentence and token cosine vs CPU ≥ 0.997 |

## Performance on Spyre

The model on the card is a bf16 model, so memory and speed are those of the
unquantized checkpoint. One card, bf16, 256-token prompt, 64 greedy tokens.
"bf16 sibling" is the unquantized checkpoint of the same model.

| Model | Load (s) | Resident (GB) | Warm prefill (ms) | Decode (ms/token) |
|---|---:|---:|---:|---:|
| Granite 4.1 3B FP8 / bf16 sibling | 51 / 37 | 8.58 / 8.58 | 124 / 118 | 68.1 / 67.8 |
| Granite 3.3 8B FP8 / bf16 sibling | 44 / 14 | 16.75 / 16.75 | 174 / 166 | 120.2 / 120.7 |
| Ministral-3 14B (block FP8) | 76 | 27.01 | 246 | 189.3 |
| Granite 4.1 30B FP8 / bf16 sibling | 283 / 58 | 58.55 / 58.55 | 480 / 484 | 415.2 / 416.0 |

Loading takes longer than for the bf16 sibling because the scales are
multiplied in on the host. Peak card memory during generation stays within
0.1 GB of resident.

## Numerical accuracy

The drift test separates **device error** (CPU vs. Spyre, same checkpoint)
from **quantization error** (bf16 sibling on CPU vs. FP8 at prefill). The KL
limits are 0.01 and 0.05 nats, respectively. The table reports maximum device
KL over prefill and four decode steps. Lower is better.

| Checkpoint | Max device KL (nats) |
|---|---:|
| Qwen3 0.6B FP8 | 2.4e-5 |
| Qwen3 0.6B FP8-dynamic | 1.5e-5 |
| Llama 3.2 1B FP8 | 8.9e-4 |
| Llama 3.2 1B FP8-dynamic | 2.2e-5 |
| OLMoE 1B-7B FP8 | **0.01354** |

**Known exception:** OLMoE exceeded the device KL limit at prefill on one Spyre
runtime image despite matching greedy tokens. Token agreement alone does not
establish that logits are within tolerance.

## Running the tests

From the repository root, run the CPU tests, the single-card drift test, or the
two-card TP test:

```bash
python -m pytest -q tests/cpu/test_fp8_*.py
python -m pytest -s -q tests/spyre/test_fp8_spyre.py
SPYRE_DEVICES=0,1 torchrun --nproc-per-node=2 -m pytest -q tests/spyre/test_tp_fp8_spyre.py
```

FP8 checkpoints in the model registry (`"quant": "fp8"`) also run through the
standard suites, for example
`pytest tests/spyre/test_e2e_smoke_spyre.py --model-path Qwen/Qwen3-0.6B-FP8`.

For implementation details, see [FP8 checkpoints in the architecture guide](../ARCHITECTURE.md#fp8-checkpoints).
