# HF Adapters for Spyre

![adapters](https://img.shields.io/badge/adapters-64-blue)
![verified](https://img.shields.io/badge/verified_checkpoints-102-green)
![compatible](https://img.shields.io/badge/compatible_models-10K%2B-orange)

Minimal runtime patches that make stock [HuggingFace Transformers](https://github.com/huggingface/transformers) models run on [Spyre](https://research.ibm.com/blog/ibm-spyre) accelerators.

No forks, no custom model classes — each adapter monkey-patches the
standard HF model at load time, replacing only the operations Spyre
cannot execute natively (RoPE, RMSNorm, KV cache management, generation
loop). Everything else — weights, tokenizer, config — comes straight
from `transformers`.

## Supported Models

**64 adapters · 10K+ compatible models**

Coverage spans **generative** (causal-LM), **embedding** (sentence-transformers),
**multimodal embedding** (CLIP, SigLIP, EmbeddingGemma 2,
Qwen3-VL-Embedding-2B, and Nemotron 3.5 Embed vectors),
**sequence classification** (sentiment / text categorisation), **structured
decisions** (variable options plus action selection), Transformers **decision
models** (`AutoModelForDecision`), **token classification**
(NER/POS), **time series forecasting** (PatchTST-FM and Granite FlowState),
**speech recognition** (CTC, RNN-T, TDT: audio→text), **vision-language**
(image→text), and
**speculative-decoding drafter** models — from
Llama / Qwen / Granite / Mistral / Phi / Gemma / OLMo / GPT decoders to BERT /
ALBERT / XLM-RoBERTa / MPNet / ModernBERT / GTE / NomicBERT encoders, the Parakeet CTC / RNN-T / TDT (FastConformer)
speech encoder, the Granite Vision 4.1 (SigLIP tower +
Granite text), Mistral3 Vision (Pixtral tower + Mistral text), Gemma 4
(encoder-free and full-vision), and Muse Glimmer multimodal VLMs, the SigLIP
dual-encoder, EmbeddingGemma 2, and Qwen3-VL-Embedding-2B for text/image embeddings,
plus the DSpark block-propose drafters for
Qwen 3 / Granite / Gemma 4 and the XPress block-propose drafter (Gemma 4 26B-A4B).
Laya support uses its optional upstream package to construct the stock decision
model; hf-adapters patches its encoder, decision transformer, and marker selection.

Support depends on layer types and dimensions as well as the HuggingFace
`model_type`. For example, the Granite adapter supports dense Mamba-2 hybrids
with attention. The **canonical, per-adapter model lists** — verified
checkpoints, also-compatible models, `head_dim` / stick-alignment details, and
Spyre numerical accuracy — live in **[ARCHITECTURE.md](ARCHITECTURE.md#verified-checkpoints)**.

## Installation

```bash
# Install core deps
uv sync

# Optional Laya typed-decision support
uv sync --extra laya

# Optional time series forecasting (Python 3.11–3.13)
uv sync --extra time-series

# Install core + dev deps
uv sync --group dev

# Install core + torch-spyre deps
uv sync --group spyre

# Install core + test deps
uv sync --group test

# Install everything
uv sync --group dev --group spyre --group test
```

## Quick Start

```python
from hf_adapters import AutoSpyreModelForCausalLM
from transformers import AutoTokenizer

model = AutoSpyreModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-8b-instruct")
tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-8b-instruct")

inputs = tokenizer(["What is 2+2?"], return_tensors="pt", padding=True)
sequences = model.generate(**inputs, max_new_tokens=5)
outputs = tokenizer.batch_decode(
    sequences[:, inputs["input_ids"].shape[1] :],
    skip_special_tokens=True,
)
print(outputs[0])
```

The only change from a stock Hugging Face script is the model class —
`AutoSpyreModelForCausalLM` instead of `AutoModelForCausalLM`. Tokenization,
generation arguments, and decoding all work the same way.

`model.generate()` follows the stock Hugging Face input and basic tensor-output
conventions, but supports a smaller set of generation features (see
[docs/generate_vs_stock_hf.md](docs/generate_vs_stock_hf.md)).

For instruct checkpoints, the convenience helper `encode_prompts()` applies the
model's chat template automatically (or plain tokenizer post-processing for base
models). It is recommended when you want canonical tokenization without manual
template handling:

```python
from hf_adapters import AutoSpyreModelForCausalLM, encode_prompts

inputs = encode_prompts(tokenizer, ["What is 2+2?"])
sequences = model.generate(**inputs, max_new_tokens=5)
```

For experimental serving through vLLM/SGLang, see the
[HF-adapters serving integration guide](docs/hf_adapters_serving_integration.md)
for the shared design, APIs, and adapter requirements.

## Structured Decisions

Laya keeps its native Agent API while patching its ModernBERT/mmBERT encoder,
two-layer decision transformer, and marker/CLS selection to run on Spyre:

```python
from hf_adapters import laya_backend

agent = laya_backend.load("convaiinnovations/laya")
result = agent.predict(
    "The production API is down and customers cannot log in.",
    {
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "payments and refunds",
                "technical": "bugs and outages",
                "other": "anything else",
            },
        }
    },
)
```

Question-type lookup, scoring, and Agent orchestration remain on CPU. Select a
bundled checkpoint with `subfolder="typed-decisions"` or `subfolder="multilingual"`.

## Embedding Models

For embedding models, use the `sentence-transformers` library with the `backend="spyre"` parameter:

```python
import hf_adapters.st_backend  # Register Spyre backend
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", backend="spyre")
embeddings = model.encode(["hello world", "how are you"])
```

The `st_backend` module automatically patches `sentence-transformers` to apply the relevant Spyre adapter when loading the model. All standard SentenceTransformer methods (`encode()`, `similarity()`, etc.) work unchanged.

## Masked Language Models

Use `AutoSpyreModelForMaskedLM` for bidirectional masked-token prediction with
encoder models. The encoder runs on Spyre and the model-specific MLM head runs on
CPU:

```python
import torch
from transformers import AutoTokenizer
from hf_adapters import AutoSpyreModelForMaskedLM

model_path = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoSpyreModelForMaskedLM.from_pretrained(model_path)
batch = tokenizer(
    [f"The capital of France is {tokenizer.mask_token}."],
    return_tensors="pt",
)

with torch.no_grad():
    outputs = model(**batch)
logits = outputs.logits
mask = batch["input_ids"].eq(tokenizer.mask_token_id)
print(tokenizer.decode(logits[mask].argmax(dim=-1)))
```

`outputs.logits` is a CPU tensor shaped
`[batch, sequence, vocab]`. This is inference-only masked-language modeling, not
left-to-right causal generation.

## Extractive Question Answering

Use `AutoSpyreModelForQuestionAnswering` with fine-tuned BERT-family QA models.
The encoder and the `qa_outputs` head both run on Spyre, so only the start/end
logits are copied back to CPU, and the normal Hugging Face output contract is
preserved:

```python
from transformers import AutoTokenizer
from hf_adapters import AutoSpyreModelForQuestionAnswering

model_path = "deepset/roberta-base-squad2"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoSpyreModelForQuestionAnswering.from_pretrained(model_path)
batch = tokenizer(
    "Where do I live?",
    "My name is Wolfgang and I live in Berlin.",
    return_tensors="pt",
)
outputs = model(**batch)
start = outputs.start_logits.argmax(dim=-1)
end = outputs.end_logits.argmax(dim=-1)
answer = tokenizer.decode(batch["input_ids"][0, start.item() : end.item() + 1])
```

Encoder task inputs must be right-padded. Masked-LM and question-answering
support inference from `input_ids`; training/loss, `inputs_embeds`, attentions,
and hidden-state collection are not currently supported.

## Sequence Classification

Use `AutoSpyreModelForSequenceClassification` for models that return a single
label per input (sentiment analysis, topic classification, natural language
inference). The encoder and the classification head both run on Spyre, so only
the logits leave the device. Returns a standard HuggingFace
`SequenceClassifierOutput` with `logits [B, num_labels]` on CPU:

```python
from transformers import AutoTokenizer
from hf_adapters import AutoSpyreModelForSequenceClassification

model_path = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoSpyreModelForSequenceClassification.from_pretrained(model_path)
batch = tokenizer(
    ["I really enjoyed this film!", "The plot was confusing and dull."],
    return_tensors="pt",
    padding=True,
)
outputs = model(**batch)
label_ids = outputs.logits.argmax(dim=-1)
labels = [model.config.id2label[i.item()] for i in label_ids]
print(labels)  # → ['POSITIVE', 'NEGATIVE']
```

## Token Classification (NER / POS)

Use `AutoSpyreModelForTokenClassification` for token-level label prediction
(named-entity recognition, part-of-speech tagging, chunking). The encoder runs on
Spyre, as does the linear `classifier` head. Returns a standard HuggingFace
`TokenClassifierOutput` with `logits [B, L, num_labels]` on CPU:

```python
from transformers import AutoTokenizer
from hf_adapters import AutoSpyreModelForTokenClassification

model_path = "dslim/bert-base-NER"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoSpyreModelForTokenClassification.from_pretrained(model_path)
batch = tokenizer(
    ["John lives in New York and works at IBM."],
    return_tensors="pt",
    padding=True,
    return_attention_mask=True,
)
outputs = model(**batch)
label_ids = outputs.logits.argmax(dim=-1)
labels = [model.config.id2label[i] for i in label_ids[0].tolist()]
print(list(zip(tokenizer.convert_ids_to_tokens(batch["input_ids"][0]), labels)))
```

## Time Series Forecasting

`AutoSpyreModelForTimeSeriesPrediction` selects an adapter from the checkpoint's
`model_type`. Both [PatchTST-FM R1](https://huggingface.co/ibm-research/patchtst-fm-r1)
and [Granite FlowState R1](https://huggingface.co/ibm-granite/granite-timeseries-flowstate-r1)
use the optional `time-series` extra. From the repository root, use
Python 3.11–3.13 and include the Spyre group on device:

```bash
uv sync --group spyre --extra time-series
```

Use `uv sync` for this extra on Spyre. The project supplies uv with
package-specific metadata for `granite-tsfm==0.3.12` to keep the locked
PyTorch and scikit-learn versions. Plain pip honors the upstream limits
(`torch<2.12` and `scikit-learn<1.8`) and may downgrade them.

Pass FP32 CPU history as `[batch, time, features]`. Use NaN for missing
observations. The model returns point forecasts and quantiles on CPU:

```python
import torch
from hf_adapters import AutoSpyreModelForTimeSeriesPrediction

checkpoint = "ibm-granite/granite-timeseries-flowstate-r1"  # or "ibm-research/patchtst-fm-r1"
model = AutoSpyreModelForTimeSeriesPrediction.from_pretrained(checkpoint)
history = torch.sin(torch.arange(512) / 12).reshape(1, 512, 1)
forecast = model(past_values=history, prediction_length=64)
print(forecast.prediction_outputs.shape)  # [1, 64, 1]
print(forecast.quantile_outputs.shape)    # [1, number of quantiles, 64, 1]
```

The returned model keeps its upstream forecasting options:

- **FlowState** takes one feature per series. Batch independent series as
  `[batch, time, 1]`. Use `scale_factor` to adjust the sampling scale and
  `prediction_type="median"` to request the median instead of the mean.
  The FP16 encoder runs on Spyre for up to 2,048 encoder steps, including
  masked forecast steps. Longer inputs use CPU FFTs between Spyre projections.
  The model reuses its transform tables and kernel spectra across batch
  sizes when the encoder length and sampling scale stay the same.
- **PatchTST-FM** accepts multiple features and supports selecting quantiles
  with `quantile_levels=[0.1, 0.5, 0.9]`. Spyre requires contiguous,
  non-overlapping patches (`patch_stride` unset or equal to `d_patch`).
  R1 reserves at least 128 of its 8,192 time steps for forecasting and
  trims older history as needed.

## Speech Recognition (CTC, RNN-T, TDT)

Use `AutoSpyreModelForCTC`, `AutoSpyreModelForRNNT` or `AutoSpyreModelForTDT` for
NVIDIA Parakeet speech-to-text models. Prepare audio with the model's own
processor and decode with `processor.batch_decode`, as with stock Hugging Face;
the conformer encoder runs on Spyre:

```python
import soundfile as sf  # pip install soundfile
from transformers import AutoProcessor
from hf_adapters import AutoSpyreModelForCTC

model_path = "nvidia/parakeet-ctc-0.6b"
processor = AutoProcessor.from_pretrained(model_path)
model = AutoSpyreModelForCTC.from_pretrained(model_path)

audio, sampling_rate = sf.read("speech.wav")  # mono, 16 kHz
inputs = processor(audio, sampling_rate=sampling_rate, return_tensors="pt")
ids = model.generate(**inputs)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

For RNN-T and TDT models, the stock transducer `generate` runs on CPU over the
Spyre encoder's outputs and returns an output object; decode its `sequences`.
`nvidia/parakeet-tdt-0.6b-v3` also writes capitals and punctuation:

```python
from hf_adapters import AutoSpyreModelForTDT

model_path = "nvidia/parakeet-tdt-0.6b-v3"
processor = AutoProcessor.from_pretrained(model_path)
model = AutoSpyreModelForTDT.from_pretrained(model_path)

inputs = processor(audio, sampling_rate=sampling_rate, return_tensors="pt")
out = model.generate(**inputs)
print(processor.batch_decode(out.sequences, skip_special_tokens=True)[0])
```

For CTC, `model(**inputs).logits` is a CPU tensor shaped `[batch, frames, vocab]`.
The encoder is compiled for 10.24 s windows; longer audio is split into windows
without overlap, so words at a window boundary can differ from a CPU run.

## Decision Models

Use `AutoSpyreModelForDecision` for Transformers decision models
(`AutoModelForDecision`), which answer typed `choice` / `score` / `noul`
questions with a probability per option. Score through the model's own
`decide`, as with stock Hugging Face; the text decoder and the decision head run
on Spyre:

```python
from transformers import AutoTokenizer
from hf_adapters import AutoSpyreModelForDecision

model_path = "vllm-sr/d3-nano"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoSpyreModelForDecision.from_pretrained(model_path)
request = {
    "state": "The production API is down and customers cannot log in.",
    "questions": {"urgent": {"type": "noul", "instructions": "Is this urgent?"}},
}
for inputs, questions in model.decision_config.prepare_inputs(request, tokenizer):
    scores = model.decide(**inputs, decision_questions=questions)
    for question, score in zip(questions, scores):
        print(question.name, question.answer(score.softmax(-1).tolist()))
```

## Multimodal Models (image → text)

For vision-language models, use `AutoSpyreModelForImageTextToText`. It loads the
full VLM via `AutoModelForImageTextToText`, prepares **both** towers (vision +
text decoder) for Spyre, and exposes a multimodal `generate`:

```python
from hf_adapters import AutoSpyreModelForImageTextToText
from transformers import AutoProcessor
from PIL import Image

# --- Granite Vision 4.1 ---
model = AutoSpyreModelForImageTextToText.from_pretrained("ibm-granite/granite-vision-4.1-4b")
processor = AutoProcessor.from_pretrained("ibm-granite/granite-vision-4.1-4b")
# Build the batch the official way — the chat template tokenizes and expands the
# image tokens in one call (the two-step text/images path mis-tiles anyres images).
image = Image.open("cat.jpg").convert("RGB")
conv = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "Briefly describe this image."},
]}]
batch = processor.apply_chat_template(
    conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
)

sequences = model.generate(**batch, max_new_tokens=64)
prompt_len = batch["input_ids"].shape[1]
texts = processor.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)
print(texts[0])

```

A multimodal checkpoint's config is registered under both auto classes:
`AutoSpyreModelForCausalLM` selects the text-only adapter (vision tower
discarded), while `AutoSpyreModelForImageTextToText` selects the combined
multimodal adapter. This works for Granite Vision (`Granite4VisionConfig`),
Mistral3 Vision (`Mistral3Config`), Gemma 4 (`Gemma4UnifiedConfig` for the
encoder-free variant, or `Gemma4Config` for the full vision-tower variants),
as well as Muse Glimmer (`MuseGlimmerConfig`; see
[ARCHITECTURE.md](ARCHITECTURE.md#multimodal-vlm-path-vision-tower--text-decoder)).

For Muse Glimmer image generation, use `meta-models/Muse-Glimmer-30B` or
`meta-models/Muse-Glimmer-1.5-30B` as the model and processor path in the
example above; the model loads in bf16 by default. The combined adapter accepts the processor's
`pixel_values` and `image_grid_thw` alongside the text inputs and also supports
text-only prompts through the same API.

## Repo Structure

```
README.md
ARCHITECTURE.md                        Detailed status, architecture docs

hf_adapters/
├── auto_spyre_model.py        Unified auto-loading interface (AutoSpyreModel, AutoSpyreModelForCausalLM)
├── hf_common.py               Shared utilities: RoPE precomputation,
│                               RMSNorm patching, LM head padding,
│                               head-dim padding, mask builders,
│                               KV cache helpers, generate loop
├── hf_*.py                    One adapter per model family (see the Model Family
│                               Coverage table in ARCHITECTURE.md for the full list)
├── st_backend.py               sentence-transformers `backend="spyre"` integration for embedding models
└── __init__.py

tests/                                 CPU tests (no Spyre required)
├── test_adapter_cpu_accuracy.py       CPU: adapter vs stock HF (causal-LM)
├── test_embed_cpu_accuracy.py         CPU: embedding hidden-states vs stock HF
├── test_vlm_e2e_cpu.py                CPU: multimodal adapter vs stock generate
├── test_load_cpu.py                   CPU: models load without errors
└── spyre/                             Spyre tests (require hardware + torch_spyre)
    ├── test_e2e_smoke_spyre.py        E2E: load + generate on Spyre
    ├── test_e2e_token_compare_spyre.py E2E: HF CPU vs adapter Spyre tokens
    ├── test_e2e_embed_compare_spyre.py E2E: HF CPU vs adapter Spyre embeddings
    ├── test_e2e_seq_classification_compare_spyre.py E2E: HF CPU vs adapter Spyre seq-classification logits
    ├── test_e2e_time_series_spyre.py E2E: point forecasts and quantiles vs FP32 CPU
    ├── test_e2e_ctc_compare_spyre.py  E2E: HF CPU vs adapter Spyre CTC logits (speech recognition)
    ├── test_e2e_transducer_compare_spyre.py E2E: HF CPU vs adapter Spyre RNN-T/TDT tokens (speech recognition)
    ├── test_vlm_e2e_spyre.py          E2E: multimodal adapter on Spyre (teacher-forced)
    └── test_load_spyre.py             Spyre: models load without errors
```

## Requirements

- Python 3.10+
- PyTorch 2.x
- `transformers`
- `sentencepiece`
- `accelerate`
- `sentence_transformers`
- `torch_spyre` (for Spyre hardware only — not needed for CPU tests)

## Running Tests

Two classes: **CPU-only** (adapter vs stock HF on CPU) and **Spyre**
(requires Spyre hardware + `torch_spyre`).

### CPU Tests (no Spyre required)

Compares adapter's patched forward pass against stock HF on CPU.
Greedy tokens must match at every step. Downloads weights on first run.

**Important**: CPU tests must be run from the repository root with pytest to ensure proper module patching:

```bash
# Adapter accuracy tests (causal-LM logits)
uv run pytest tests/test_adapter_cpu_accuracy.py                  # all causal-LM models
uv run pytest tests/test_adapter_cpu_accuracy.py -k qwen3         # one model (manual + auto-loader)
uv run pytest tests/test_adapter_cpu_accuracy.py -k "qwen3 and manual"    # manual adapter only

# Embedding accuracy tests (hidden-states)
uv run pytest tests/test_embed_cpu_accuracy.py                    # all embedding models
uv run pytest tests/test_embed_cpu_accuracy.py -k bge_base        # one model

# Load test (verify models load without errors)
uv run pytest tests/test_load_cpu.py                              # CPU load test
```

**Note**: Do not run CPU tests with `python tests/test_*.py` — this bypasses pytest's conftest.py setup and will cause import errors. Always use `pytest` (or `uv run pytest`).

### Spyre Tests (requires Spyre hardware)

The Spyre lane lives under `tests/spyre/` and is also pytest-driven (not
`python tests/...`). Each test is parametrized off the model registry using
HF paths as test IDs. Select a specific model with `-k <path-substring>` or
`--model-path <hf-path>`. Run from the repository root.

> **Note:** Inside a Spyre container where a virtualenv is already active, drop
> the `uv run` prefix and use `pytest` directly (e.g.
> `pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py --model-path ...`).

```bash
# E2E smoke test (real weights, verify non-trivial output)
uv run pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py                                                   # one representative model per adapter
uv run pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py -k "granite-3.3-2b"                               # one model by path substring
uv run pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py --model-path ibm-granite/granite-3.3-2b-instruct  # exact model by HF path
uv run pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py --model-path ibm-granite/granite-3.3-8b-instruct  # model not in default collection

# E2E token comparison (HF CPU vs adapter Spyre, per-step greedy tokens)
uv run pytest -s -vvv tests/spyre/test_e2e_token_compare_spyre.py -k "granite-3.3-2b"

# E2E embedding comparison (HF CPU vs adapter Spyre, hidden-states cosine)
uv run pytest -s -vvv tests/spyre/test_e2e_embed_compare_spyre.py -k "bge-base"

# E2E time series forecasting (both checkpoints, or set MODEL_PATH for one)
make time-series-compare-tests

# E2E CTC speech recognition (HF CPU vs adapter Spyre logits + greedy ids)
uv run pytest -s -vvv tests/spyre/test_e2e_ctc_compare_spyre.py

# E2E RNN-T / TDT speech recognition (HF CPU vs adapter Spyre encoder features + tokens)
uv run pytest -s -vvv tests/spyre/test_e2e_transducer_compare_spyre.py

# E2E multimodal VLM (image→text; teacher-forced per-step logit comparison)
uv run pytest -s -vvv tests/spyre/test_vlm_e2e_spyre.py -k "granite-vision"

# Load test (verify a model loads on Spyre without errors)
uv run pytest -s -vvv tests/spyre/test_load_spyre.py
```

`-s -vvv` matches each test's documented usage and shows the per-step comparison
tables the token / embedding / VLM tests print.

Numerical gating depends on the workload. The blocking causal token-comparison
lane requires exact greedy top-1 agreement with CPU over prefill and four decode
steps. The VLM lane instead asserts a per-step logit cosine floor because its
open-ended caption prompts can produce near-tied top-1 candidates (see
[ARCHITECTURE.md](ARCHITECTURE.md#vision-language-imagetext)).

### Daily model prefill benchmarks

The [Daily model prefill benchmarks](.github/workflows/daily_granite_prefill.yaml)
run every day at **03:17 UTC** and can also be started with **Run workflow** in
GitHub Actions. The workflow first reads `nightly.models` from
[`tests/model_lists/perf.yaml`](tests/model_lists/perf.yaml) at the selected
commit and groups the listed checkpoints by their adapter in the model registry.
Each adapter gets one job on an `image_torch_spyre` single-card runner. All its
checkpoints and benchmark cases run sequentially on that same pod and card;
different adapters can run in parallel. Edit `nightly.models` to change the
daily model set. The schedule becomes active after merging into `main`.

To benchmark the `weekly.models` list instead, start the workflow manually and
set **model_list** to `weekly` (default `nightly`):

```bash
gh workflow run daily_granite_prefill.yaml -f model_list=weekly
```

Manual runs can also pick the benchmark mode and shape:

| Input | Values | Default |
|---|---|---|
| `hf_mode` | `core`, `extended`, `both`, `native_ttft`, `prefill` (one-token request), or `full_model` (whole `generate()`: prefill + decode) | `core` |
| `hf_config` | `"batch prompt_len max_new_tokens"` for `both`, `prefill`, or `full_model`; `both` forces prefill to one new token | `1 512 1` for `prefill`, `1 512 5` for generation |
| `benchmark_cases` | Explicit, ordered `"mode batch prompt_len max_new_tokens"` cases separated by semicolons; overrides `hf_mode` and `hf_config` | Empty |
| `model` | Exact checkpoint from the selected model list; empty runs the entire list | Empty |
| `decode_trace` | Append an opt-in TTFT/ITL trace case for the selected Granite 3.3 2B checkpoint | `false` |

`core` runs nine cases: batch 1 at 128, 512, and 1024 prompt tokens and batch 4
at 512, each with a one-token prefill case and a 32-token generation case. It
also runs batch 1, prompt 512, generation 5 for historical comparisons.
`extended` adds a batch-1, 2048-token prompt pair and a 128-new-token generation
case at batch 1, prompt 512. Pilot longer cases on the nightly list before
running them across the weekly list; unsupported shapes fail rather than being
replaced with smaller ones by this workflow.

```bash
gh workflow run daily_granite_prefill.yaml -f model_list=nightly -f hf_mode=core
gh workflow run daily_granite_prefill.yaml -f model_list=weekly \
  -f 'benchmark_cases=prefill 1 512 1; full_model 1 512 5; prefill 1 1024 1; full_model 1 1024 5'
```

Scheduled runs still use `nightly.models` with `prefill` and `1 512 1`. Runs
queue by model list and event type. To compare cases on the same pod, request
them in one dispatch, not in separate workflow runs. For `full_model`, model
loading and warmup rows show `not reported` when the suite's log does not expose
them in the format the summary reads; the benchmark metrics are always required.

The suite's `decode` mode is not offered: in the runner image's
spyre-perf-suite build it times a whole `generate()` (prefill included), so its
results duplicate `full_model`.

To pilot the separate `--decode-trace` path on the same card as the usual
benchmark cases:

```bash
gh workflow run daily_granite_prefill.yaml -f model_list=weekly \
  -f model=ibm-granite/granite-3.3-2b-instruct -f decode_trace=true -f hf_mode=both
```

The optional case uses batch 1 and a fixed short prompt, two untraced warmups,
and one trace containing the first token (TTFT) and 32 subsequent token steps
(ITL). The job summary uses the outermost `torch-spyre` timings and uploads
the per-step trace report. These are instrumented model timings, not streaming
client measurements or measurements of the configured `hf_config` shape. This
pilot does not enable TTFT/ITL for the full nightly or weekly sweep.

Each benchmark job installs this hf-adapters checkout and the `perf` dependency
group from `uv.lock`, preserving the image's PyTorch and torch-spyre builds. It uses the
spyre-perf-suite source already present at `/home/senuser/spyre-perf-suite` in
the runner image and runs:

```bash
python run_benchmark.py --hf-only --hf-model "$model" --hf-mode "$mode" --hf-config "$config"
```

Each case uses a fresh temporary directory. The benchmark output and generated
`report_hf.txt` are printed in the adapter's job log. A failed case fails the
job after the remaining cases have run. Each successful case adds a Markdown
table of the full-model timings in milliseconds, including model
loading and warmup as separate, excluded setup timings. The suite also measures
a one-block slice of the model; those results stay in the raw log and are not
summarized. The summary adds the measured request count, median and range when
the suite logs a complete set of samples. The one-token request is a proxy for
time to first token, not a streaming measurement. Generation throughput uses a
fixed output count only when the suite confirms it. PT-Util stays out of the
summary pending spyre-perf-suite #315.

Each adapter job uploads case logs, raw reports, and runner and software
metadata. The suite wrapper currently sets one warmup and five measured
requests; the workflow does not change those counts or report p95 from that
sample. This workflow does not ingest results into ClickHouse. The filename remains
`daily_granite_prefill.yaml` for existing CLI invocations.

#### Export a completed run to Excel

For paired request latency and TTFT measured by `hf-adapters` itself, dispatch
`hf_mode=native_ttft` with the nightly or weekly list:

```bash
gh workflow run daily_granite_prefill.yaml -f model_list=weekly -f hf_mode=native_ttft
```

This mode runs one-token and 32-token requests for each of four shapes: batch 1
with 128, 512, or 1024 input tokens, and batch 4 with 512 input tokens. All eight
cases run on the same pod per adapter, with two warmups and 20 measured requests
per case. Benchmark details includes aggregate output tokens/s for generation.
It uses the adapter's benchmark recorder rather than the runner-image suite;
device profiling metrics are not collected. The Excel comparison reports median
wall time for both cases. TTFT remains in the raw `result.json` in each adapter
artifact but is omitted from Excel.
This mode is manual only and does not accept overrides or a separate decode trace.

Use the artifact-based exporter on a completed run of this workflow. It needs
Python, an authenticated `gh` CLI for downloads, and the Codex Node runtime
with `@oai/artifact-tool` for Excel rendering. Set `HF_BENCH_NODE_RUNTIME` to
that runtime directory if it is installed outside the standard Codex cache.

```bash
python .github/scripts/export_hf_benchmark_xlsx.py --run 51583390028 --output hf-benchmark-51583390028.xlsx
```

Use `--artifacts PATH` instead of `--run` to work offline with extracted
`hf-benchmarks-*-attempt-*` directories. Older runs without those artifacts,
including the December 7 sweep, are not exporter inputs. The workbook records
full-layer prefill and full-generation timings by shape, measured request
samples, and the job outcome and runner metadata. The Benchmarks tab compares
prefill and full-generation wall times side by side for each checkpoint,
batch and prompt length. Color compares checkpoints only within the same shape
and output budget. If a case was repeated, the comparison displays the median
of its case medians (native) or means (suite); Benchmark details keeps each case.
For suite runs, measured ITL appears on a separate short-prompt trace row.
The exporter excludes one-block
results, standalone decode results, and PT-Util. Missing measurements stay
blank, and the job outcome remains visible even if a failed job produced a report.

## Development

### Pre-commit Hooks

This project uses [pre-commit](https://pre-commit.com/) to enforce code quality checks before each commit. The following hooks are configured:

- **Trailing whitespace / end-of-file fixer / mixed line endings**
- **File checks**: YAML, TOML, JSON validation; large file guard (>1 MB); merge conflict markers; debug statements
- **[Black](https://github.com/psf/black)** — code formatting
- **[Ruff](https://github.com/astral-sh/ruff-pre-commit)** — linting with auto-fix
- **[mypy](https://github.com/pre-commit/mirrors-mypy)** — static type checking (runs on `hf_adapters/` only)

### Setup

```bash
uv sync --group dev

pre-commit install          # activate hooks in your local clone
```

### Usage

Hooks run automatically on `git commit`. To run manually against all files:

```bash
pre-commit run --all-files
```

## License

Apache 2.0
