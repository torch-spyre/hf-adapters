# Architecture

How the HuggingFace Transformers adapters work, what they change, and
which models are supported on Spyre.

## Verified Checkpoints

### Generative (causal-LM)

| Model | model\_type | head\_dim | D/2 | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|-----|--------------|-------------|---------------|-----------|
| Qwen3 0.6B | qwen3 | 128 | 64 | Yes | Yes | Yes | Yes |
| Qwen3.5 2B | qwen3\_5 | 256 (64 rotary) | 32 rotary | Yes | Yes | Yes | Yes |
| Qwen3.8 27B | qwen3\_5 | 256 (64 rotary) | 32 rotary | Yes | Yes | Yes | Yes |
| Qwen3.6 35B-A3B | qwen3\_5\_moe | 256 (64 rotary) | 32 rotary | Yes | Yes | Yes | Yes (single card and 2-card TP) |
| Qwen4 35B-A3B (text) | qwen4\_moe / qwen4\_moe\_text | 256 (64 rotary) | 32 rotary | Yes | Yes | Yes | Yes (single card and 2-card TP) |
| LFM2 350M | lfm2 | 64→128 | 64 | Yes (padded) | Yes | Yes | Yes |
| Granite 3.3 8B | granite | 128 | 64 | Yes | Yes | Yes | Yes |
| Granite 3.3 2B | granite | 64→128 | 64 | Yes (padded) | Yes | Yes | Yes |
| Granite 4.0 1B Instruct | granitemoehybrid | 128 | 64 | Yes | Yes | Yes | Yes |
| Granite 4.0 H 350M | granitemoehybrid | 64 | N/A (NoPE) | Yes | Yes | Yes | Yes |
| Granite 4.0 H 350M Base | granitemoehybrid | 64 | N/A (NoPE) | Yes | Yes | Yes | Yes |
| Granite 4.0 H 1B | granitemoehybrid | 128 | N/A (NoPE) | Yes | Yes | Yes | Yes |
| Granite 4.0 H Micro | granitemoehybrid | 64 | N/A (NoPE) | Yes | Yes | Yes | Yes |
| Granite 4.0 H Micro Base | granitemoehybrid | 64 | N/A (NoPE) | Yes | Yes | Yes | Yes |
| Granite 4.1 20B | granite_swa | 128 | 64 | Yes | Yes | Yes | Yes |
| SmolLM3 3B | smollm3 | 128 | 64 | Yes | Yes | Yes | Yes |
| Llama 3.2 3B | llama | 128 | 64 | Yes | Yes | Yes | Yes |
| EXAONE 3.5 2.4B Instruct | exaone | 80→128 | 64 | Yes (padded) | Yes | Yes | Yes (fp16) |
| TinyLlama 1.1B | llama | 64→128 | 64 | Yes (padded) | Yes | Yes | Yes |
| Qwen2.5 7B | qwen2 | 128 | 64 | Yes | Yes | Yes | Yes |
| Qwen2.5 1.5B | qwen2 | 128 | 64 | Yes | Yes | Yes | Yes |
| Mistral 7B v0.3 | mistral | 128 | 64 | Yes | Yes | Yes | Yes |
| Phi-4 mini | phi3 | 128 | 64 | Yes | Yes | Yes | Yes |
| Phi-3.5 mini | phi3 | 96→128 | 64 | Yes (padded) | Yes | Yes | Yes |
| OLMo 1B | olmo | 128 | 64 | Yes | Yes | Yes | Yes |
| OLMo2 1B | olmo2 | 128 | 64 | Yes | Yes | Yes | Yes |
| OLMo 3 7B Instruct | olmo3 | 128 | 64 | Yes | Yes | Yes | Yes (bf16) |
| OLMoE 1B-7B | olmoe | 128 | 64 | Yes | Yes | Yes | Yes |
| GPT-OSS 20B (MoE) | gpt\_oss | 64→128 | 64 | Yes (padded) | Yes | Yes | Yes (bf16) |
| Falcon 3 1B | llama | 256 | 128 | Yes | Yes | Yes | Yes |
| DeepSeek-Coder 1.3B | llama | 128 | 64 | Yes | Yes | Yes | Yes |
| Yi 1.5 6B | llama | 128 | 64 | Yes | Yes | Yes | Yes |
| Granite Vision 4.1 4B (text backbone) | granite (text) | 64→128 | 64 | Yes (padded) | Yes | Yes | Yes |
| Gemma 4 12B | gemma4\_unified | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 4 26B-A4B (MoE) | gemma4 (MoE, `enable_moe_block`) | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 4 E2B | gemma4 | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 4 E4B | gemma4 | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 4 31B | gemma4 | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 4 31B Instruct | gemma4 | 256 / 512 | 128 / 256 | Yes | Yes | Yes | Yes |
| Gemma 3 1B | gemma3\_text | 256 | 128 | Yes | Yes | Yes | Yes |
| Muse Glimmer 30B (text backbone) | muse\_glimmer | 128 | 64 | Yes | Yes | Yes | Yes (bf16) |
| Muse Glimmer 1.5 30B (text backbone) | muse\_glimmer | 128 | 64 | Yes | Yes | Yes | Yes (bf16) |
| Gemma 2 9B | gemma2 | 256 | 128 | Yes | Yes | Yes | Yes |
| GPT-2 124M | gpt2 | 64 | n/a (no RoPE) | Yes | Yes | Yes | Yes |
| GPT-Neo 125M | gpt_neo | 64 | n/a (no RoPE) | Yes | Yes | Yes | Yes |
| OPT 125M | opt | 64 | n/a (no RoPE) | Yes | Yes | Yes | Yes |
| Pythia 70M | gpt_neox | 64→128 | 16 (partial) | Yes (padded) | Yes | Yes | Yes |
| Ministral-8B Instruct | ministral | 128 | 64 | Yes | Yes | Yes | Yes |
| Mistral Small 3 24B | mistral3 | 128 | 64 | Yes | Yes | Yes | Yes |
| Ministral-3 14B Instruct | mistral3 | 128 | 64 | Yes | Yes | Yes | Yes |

**CPU Accurate** = adapter produces identical greedy tokens to stock HF on CPU.
**Spyre Compiles** = `torch.compile(block_forward)` succeeds on Spyre.
**Spyre Runs** = block produces output (no crash/NaN).

### Diffusion LM (block-diffusion)

| Model | model\_type | head\_dim | D/2 | Stick Aligned | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|-----|--------------|---------------|-----------|
| DiffusionGemma 26B-A4B-it (bf16, TP=2) | diffusion\_gemma | 256 / 512 | 128 / 256 | Yes | Yes | Yes |

**Spyre Compiles** = `torch.compile(encoder_block)` and `torch.compile(decoder_block)` succeed on Spyre.
**Spyre Runs** = block-diffusion generate loop produces coherent text (verified: "Why is the sky blue?" → multi-paragraph Rayleigh scattering answer, bf16, TP=2).

CPU Accurate does not apply: DiffusionGemma has no greedy AR token sequence to compare — correctness is assessed by output coherence on Spyre directly. MoE router + experts run on CPU at every layer by design (nonzero + Python loop over alive experts, not compilable).

**Gemma 4 26B-A4B (MoE):** 128 experts, top-8 routing. Prefill uses a persistent
expert loop (all experts evaluated, routed via `keep_by_index` + coarse-tile
carried sum). Decode gathers hidden/output chunks per selected expert through
expert-major views that alias the prefill pools: gate/up keep their gather
layout (down stored in matmul-weight order), so no second weight stack exists.
The chunk count is derived once at load — the fewest stick-legal chunks that
spread the `top_k * chunks` gathered entries over the most cores (4 for Gemma 4
on 32 cores); `SPYRE_MOE_CHUNKS` overrides it. Entry construction broadcasts
the widened expert index against load-time device constants (one kernel, no
per-call constants), gate/up partial sums reduce a contiguous chunk axis
before the activation, and the down parts reshape in place. A derived count of
1 keeps the whole-expert `for_each_tile` path instead. Decode still runs
attention, layernorms, FFN and MoE on Spyre. The smoke and token-compare tests
cover full-model generation.

For decode batches, the routed MoE region slices the stick-aligned hidden rows
into single-token inputs and concatenates their outputs inside the compiled
block. Spyre cannot lower a flattened multi-token `[tokens, top_k]` gather:
its packed sub-stick rows produce an unsupported `floor(row/top_k)` stick
coordinate. The batch-1 path is unchanged, and the remaining block work (dense
FFN, attention, TP reduction) stays batched.

**OLMoE 1B-7B:** 64 experts, top-8 routing with the checkpoint's
unnormalized selected probabilities. Prefill evaluates all experts persistently;
decode gathers only the selected experts. The BF16 path compiles and runs
end-to-end with 5/5 top-1 agreement against the CPU reference.

**GPT-OSS 20B:** 32 experts, top-4 routing, 24 layers alternating 128-token
sliding-window and full attention, 64 query / 8 KV heads at `head_dim=64`, and
YaRN RoPE. The MXFP4 checkpoint is dequantized to bf16 by Transformers at load
time (it will not use MXFP4 kernels while Spyre is the active accelerator). The
adapter deviates from stock HF in four ways, all documented under
*Model-Specific Adaptations*: attention sinks, biased experts with the clamped
SwiGLU-OAI activation, a top-k-only router softmax, and `head_dim` padding.
Verified on CPU (fp32 logits are bit-identical to stock HF; bf16 greedy output
matches `generate()`) and on Spyre (single card, bf16).

### Speculative-decoding drafter (block-propose)

| Model | model\_type | Target | head\_dim | D/2 | Stick Aligned | Oracle Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|--------|---------|-----|--------------|----------------|---------------|-----------|
| XPress Gemma 4 26B-A4B b16 (`UIUC-SSAIL/gemma4-26b-a4b-XPress-b16`) | qwen3 (`Qwen3XPressModel`) | Gemma 4 26B-A4B | 128 | 64 | Yes | Yes | Yes | Yes |

**Oracle Accurate** = `propose_block` matches a plain-PyTorch transcription of the speculators training code on CPU (`tests/cpu/test_xpress_cpu.py`; a drafter has no stock-HF `generate` to compare against).
**Spyre Runs** = `tests/spyre/test_xpress_draft_spyre.py` holds block-hidden and base-logit cosine ≥ 0.99 against the fp32 oracle on the real checkpoint (bf16: 0.9998 / 0.9999).

### Image Classification

| Checkpoint | model\_type | Spyre dtype | Verification |
|------------|-------------|-------------|--------------|
| `microsoft/resnet-50` | resnet | bf16 | Spyre logits vs. stock CPU FP32: cosine ≥ 0.99 and exact top-1 agreement |

Load it with `AutoSpyreModelForImageClassification.from_pretrained("microsoft/resnet-50")`
and pass the `pixel_values` from the stock `AutoImageProcessor` to the model.
The adapter folds inference BatchNorm into the stock convolutions and compiles
the stem convolution, residual blocks, global average pool, and classification
head for Spyre. The stem's padded max pool runs on CPU.

The image-classification comparison runs in the regression, trunk, and unit CI
tiers. Run it on a Spyre host with
`make image-classification-compare-tests MODEL_PATH=microsoft/resnet-50`.

### Vision-Language (image→text)

Full multimodal VLMs combine a vision tower (image → patch features) with a
causal text decoder (features + prompt → generated text). The text decoder runs
on Spyre; depending on the adapter, frontend operations or the full vision
tower run on CPU (see Multimodal VLM Path below).

| Model | model\_type | Towers | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|--------|-----------|--------------|-------------|-----------|
| Granite Vision 4.1 4B | granite4\_vision | SigLIP vision + Granite text | Yes (padded) | Yes | Yes | Yes |
| Mistral-Small-3.1-24B-Instruct-2503 | mistral3 | Pixtral + Mistral text | Yes (padded) | Yes | Yes | Yes |
| Ministral-3-14B-Instruct-2512 | mistral3 | Pixtral + Ministral3 text | Yes (padded) | Yes | Yes | Yes |
| Gemma 4 12B IT | gemma4\_unified | Encoder-free vision embedder + Gemma 4 text | Yes | Yes | Yes | Yes |
| Gemma 4 E2B | gemma4 | Gemma 4 vision tower + PLE/KV-sharing text | Yes | Yes | Yes | Yes |
| Gemma 4 26B-A4B | gemma4 | Gemma 4 vision tower + MoE text | Yes | Not run | Yes | Yes |
| Muse Glimmer 30B | muse\_glimmer | Muse vision tower + shared Muse text decoder | Yes (padded) | Local FP32 check | Yes | Yes (bf16) |
| Muse Glimmer 1.5 30B | muse\_glimmer | Muse vision tower + shared Muse text decoder | Yes (padded) | Local FP32 check | Yes | Yes (bf16) |
| Qwen/Qwen3.5-2B | qwen3\_5 | Qwen3.5 vision tower (CPU) + hybrid text decoder | Yes (padded RoPE) | Yes | Yes (decoder) | Yes (bf16) |
| Qwen/Qwen2-VL-2B-Instruct | qwen2\_vl | Qwen2-VL vision tower (CPU) + Qwen2 GQA decoder | Yes (128) | Yes (fp32) | Yes (decoder) | Yes (bf16) |
| Qwen/Qwen2.5-VL-3B-Instruct | qwen2\_5\_vl | Qwen2.5-VL vision tower (CPU) + Qwen2 GQA decoder | Yes (128) | Yes | Yes (decoder) | Yes (bf16) |
| Qwen/Qwen3-VL-2B-Instruct | qwen3\_vl | Qwen3-VL vision tower (CPU) + DeepStack + Qwen3 GQA decoder | Yes (128) | Yes (fp32) | Yes (decoder) | Yes (bf16) |
| Qwen/Qwen3.5-35B-A3B | qwen3\_5\_moe | Qwen3.5 vision tower (CPU) + hybrid MoE decoder | Yes (padded RoPE) | Tiny FP32 parity | Pending | Pending |
| Qwen/Qwen3-VL-30B-A3B-Instruct | qwen3\_vl\_moe | Qwen3-VL vision tower (CPU) + DeepStack + MoE text decoder | Yes (head dim 128) | Yes (teacher-forced logits) | Yes (decoder) | Yes (bf16, single card) |

Local tiny-model FP32 generation checks match stock Hugging Face for Muse Glimmer. On the full
bf16 checkpoint, the strict CPU caption-equality test currently produces a
different continuation from stock; exact CPU caption parity is not claimed.
Spyre prefill plus four teacher-forced decode steps match all five stock top-1
tokens with logit cosine ≥ 0.999991, and image generation identifies the sample
Pallas's cat and snowy setting.

Qwen2-VL-2B-Instruct matches all five FP32 stock top-1 tokens on BF16 Spyre
(minimum logit cosine 0.999317) and produces the same caption on the sample image.
Qwen2.5-VL-3B-Instruct matches all five stock top-1 tokens on Spyre (minimum
logit cosine 0.999708) and produces the same free-run caption on the sample image.

Qwen3-VL-30B-A3B-Instruct matches all five stock top-1 tokens with logit cosine
≥ 0.99888 across prefill and four teacher-forced decode steps. Its greedy caption
matches the stock Hugging Face caption on the sample image.
On CPU, bf16 greedy wording differs, but the same-prefix logit cosine stays
≥ 0.99757. The tiny FP32 regression also matches stock generation and logits.

**CPU Accurate** = adapter `generate` matches stock `model.generate` token-for-token on CPU, except where the table specifies teacher-forced logit comparison (`test_vlm_e2e_cpu.py`).
**Spyre Runs** = `test_vlm_e2e_spyre.py` drives the adapter teacher-forced on stock's tokens and asserts per-step logit cosine ≥ 0.99 vs the CPU reference over prefill + decode steps (top-1 agreement is reported, not asserted — an open-ended caption hits near-ties where the bf16-substrate winner is numerically arbitrary; see Multimodal VLM Path). granite-vision-4.1 holds cosine ≥ 0.99991 at every step and produces a correct, coherent caption. Gemma 4 12B IT runs in **bf16** (like the rest of the Gemma family, it overflows its residual stream in fp16) and holds cosine ≥ 0.99939 at every step with 5/5 top-1 agreement. Gemma 4 E2B holds cosine ≥ 0.99502 with 4/5 top-1 agreement after preserving stock PLE and mask semantics and running its 16-layer vision transformer on Spyre. Gemma 4 26B-A4B holds cosine ≥ 0.99956 with 4/5 top-1 agreement while running its 27-layer vision transformer on Spyre.

### Embedding

Use `st_backend` for the sentence-transformers API, or call `prefill_embed` / `prefill_encoder` directly from stock HF models.

| Model | model\_type | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|--------------|-------------|---------------|-----------|
| Qwen3-Embedding 0.6B | qwen3 | 128 | Yes | Yes | Yes | Yes |
| GTE-Qwen2-1.5B | qwen2 | 128 | Yes | Yes | Yes | Yes (accuracy diverges from CPU) |
| E5-Mistral-7B | mistral | 128 | Yes | Yes | Yes | Yes |
| Linq-Embed-Mistral | mistral | 128 | Yes | Yes | Yes | Yes |
| SFR-Embedding-Mistral | mistral | 128 | Yes | Yes | Yes | Yes |
| BGE-base-en-v1.5 | bert | 64 | Yes | Yes | Yes | Yes |
| all-MiniLM-L6-v2 | bert | 32→64 | Yes (padded) | Yes | Yes | Yes |
| `sentence-transformers/paraphrase-albert-small-v2` | albert | 64 | Yes | Yes | Yes | Yes |
| BGE-M3 | xlm-roberta | 64 | Yes | Yes | Yes | Yes |
| sentence-camembert-base | camembert | 64 | Yes | Yes | Yes | Yes |
| sentence-camembert-large | camembert | 64 | Yes | Yes | Yes | Yes |
| all-mpnet-base-v2 | mpnet | 64 | Yes | Yes | Yes | Yes |
| nomic-embed-text-v1.5 | nomic\_bert | 64→128 | Yes (padded) | Yes | Yes | Yes |
| gte-multilingual-base | gte | 64→128 | Yes (padded) | Yes | Yes | Yes |
| ModernBERT-embed-base | modernbert | 64→128 | Yes (padded) | Yes | Yes | Yes |
| GTE-ModernBERT-base | modernbert | 64→128 | Yes (padded) | Yes | Yes | Yes |
| Granite-Embedding-97m-multilingual-r2 | modernbert | 32→128 | Yes (padded) | Yes | Yes | Yes |
| EmbeddingGemma 300M | gemma3\_text | 256 | Yes | Yes | Yes | Yes (bf16) |

**CPU Accurate** = adapter hidden-states have cosine similarity ≥ 0.999 vs stock HF on CPU (the bound accommodates the bf16-native EmbeddingGemma; fp16 models clear it with wide margin).
**Spyre Compiles / Spyre Runs** = via `test_e2e_embed_compare_spyre.py`. GTE-Qwen2 compiles and executes end-to-end on Spyre but its pooled embeddings drift from the CPU reference; the Qwen3/Mistral/BERT/XLM-RoBERTa/MPNet/ModernBERT/GTE/NomicBERT encoder paths match within fp16 noise. EmbeddingGemma runs in **bf16** (fp16 overflows its residual stream) and matches the bf16 CPU reference within bf16 noise (per-token cosine ≥ 0.999; pooled ≥ 0.99).

ALBERT projects its factorized embeddings to the hidden width, then follows the
checkpoint's logical layer schedule. The native Spyre path reuses compiled
blocks for shared weight groups.

### Multimodal Embedding (text/image→vectors)

`hf_clip.py` and `hf_siglip.py` adapt CLIP and fixed-resolution SigLIP dual
encoders for text/image retrieval and similarity scoring. Both belong to
`MULTIMODAL_EMBEDDING_MODELS` and are verified by
`test_sentence_transformers_multimodal_spyre.py`, which compares SentenceTransformers
`encode()` on CPU against `backend="spyre"` for text, a single image, and an image
list (`make sentence_transformers_multimodal_tests`, CI suite key:
`sentence_transformers_multimodal`).

| Model | model\_type | Text / vision head\_dim | Embedding width | Status |
|-------|-----------|------------------------|-----------------|--------|
| sentence-transformers/clip-ViT-B-32 | clip | 64 / 64 | 512 | Verified: text and single-image scenarios |
| google/siglip2-giant-opt-patch16-384 | siglip | 72→128 / 96→128 | 1536 | Verified: text and single-image scenarios |
| nvidia/Nemotron-3.5-Embed-1B-BF16 | mistral3 / ministral3 | 128 / 64 | 2048 | Verified: text, image, and combined text/image scenarios (bf16) |
| Qwen/Qwen3-VL-Embedding-2B | qwen3\_vl | 128 / 64→128 | 2048 | Verified: text, image, and combined text/image scenarios (bf16) |
| google/embeddinggemma-2 | embedding\_gemma2 | 256 / 512 text; 64→128 vision | 768 | Verified: CPU and Spyre (bf16), text/scalar image/image list, exact caption ranking |

`hf_qwen3_vl_embedding.py` preserves HF's multimodal frontend, including
spatial M-RoPE, packed image/video vision attention, and DeepStack injection
into the first text layers. Text reuses Qwen3's compiled blocks in cache-free
prefill mode; vision Q/K/V/O reuse the shared head-padding helpers with the
original attention scale. Both towers use shared matrix RoPE. Token lookup,
vision Conv3d patch embedding, learned position interpolation, patch mergers,
and media scattering stay on CPU. SentenceTransformers preserves the
adapter-prepared forward through the shared `_preserve_prepared_forward`
contract. An explicit placement opt-in keeps helpers resident on CPU across
repeated ST encodes.

Load with `SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B", backend="spyre")`
after importing `hf_adapters.st_backend`, or use `AutoSpyreModel` with an
`AutoProcessor`. Automatic routing is scoped to this exact Hub ID and its
`Qwen3VLConfig`; generative Qwen3-VL checkpoints retain `SpyreNoAdapterError`
in the generic and causal-LM auto-model APIs. SentenceTransformers retains the
checkpoint's chat template,
instructions, last-token pooling, normalization, and dimension truncation.
The checkpoint defaults to **bfloat16** and outputs 2048-dimensional vectors.
SentenceTransformers 6.2.0 or newer is needed for mixed device placement; the
processor also requires torchvision (`uv sync --group test` on the pod).
Generation caches, intermediate hidden-state/attention outputs, and custom 4D
text masks are unsupported. Offline tests cover text padding, 2D/3D/4D position
IDs, packed images/video frames, mixed image/video DeepStack features, full-graph
capture, and exact CPU helper-buffer preservation. The [Spyre comparison](https://github.com/torch-spyre/hf-adapters/actions/runs/45580443413/job/139089705616)
passes with minimum cosine 0.999685 for text, 0.999454 for scalar/list images,
and 0.999400 for combined text/image inputs, with matching caption ranking and
no model device transfers during repeated encodes. Rotated vision Q/K tensors
are made contiguous before SDPA, following the Gemma 4 vision executor.

`hf_mistral3_embed.py` supports Nemotron 3.5 Embed's bidirectional Ministral3
text encoder and reuses the Pixtral vision executor. Both transformer towers
run compiled blocks on Spyre, preserving YaRN RoPE and the position-dependent
Llama 4 query scaling. Pixtral uses stock HF axial RoPE at its native head width.
Stock HF retains image feature selection, spatial merging, projection, and
placeholder scattering on CPU. It uses the `_preserve_prepared_forward`
contract from PR #844 so SentenceTransformers retains the adapter-prepared
public forward. The placement opt-in keeps CPU token lookup, image preprocessing,
and SentenceTransformers pooling and normalization resident across repeated encodes.

Load with `SentenceTransformer("nvidia/Nemotron-3.5-Embed-1B-BF16", backend="spyre")`
after importing `hf_adapters.st_backend`. The checkpoint defaults to **bfloat16**
and produces 2048-dimensional vectors for text, images, and combined text/image
inputs. Its saved `query` and `document` prompts remain available through
`encode_query()` and `encode_document()`. Automatic dispatch distinguishes the
bidirectional text config from generative Mistral3 checkpoints, including local
saved checkpoints. Generation caches, intermediate text states/attention outputs,
custom 4D masks, and sliding-window text configs are unsupported. CPU tests cover
fp32/bf16 parity, left/right padding, image placement, packed images of different
sizes, feature-layer selection, long-position scaling, full-graph capture, and
exact CPU helper-buffer preservation. The Spyre comparison on 2026-11-29
(Transformers 5.23.0, SentenceTransformers 6.2.0) passes with minimum cosine
0.999673 for text, 0.999939 for scalar/list images, and 0.999962 for combined
inputs. All embeddings are finite, caption ranking matches CPU, helper buffers
are preserved exactly, and repeated encodes do not relocate model tensors.
Query scales are materialized across head channels on CPU to avoid a Spyre
layout-propagation failure when broadcasting a singleton channel axis.

Multi-image batches remain excluded from the suite pending
[#747](https://github.com/torch-spyre/hf-adapters/issues/747).

`hf_embeddinggemma2.py` adapts `google/embeddinggemma-2` through
`AutoSpyreModel` and SentenceTransformers. Its bidirectional text encoder reuses
the Gemma 4 compiled Q/K/V-normalized sandwich blocks, with projection-only PLE
and a 768-wide output projection. Local attention uses an inclusive symmetric
512-token radius. EmbeddingGemma 2 multiplies RMSNorm weights in float32 before
casting back to bf16; the shared block executor accepts that norm function while
retaining Gemma 4's default cast order. The Gemma 4 vision encoder also runs on
Spyre, padding its 64-wide attention heads to 128. HF retains placeholder
replacement, patch positioning, spatial pooling, audio/video assembly, and
the public model output. Text execution follows the standard
`_run_backbone_forward` and shared `prefill_embed` path, including preassembled
multimodal embeddings. The audio tower and dynamic frontend run on CPU.
CPU tests cover image, video and audio inputs; the checkpoint suite covers text,
a scalar image, an image list, cosine scores, and caption ranking.

The default entry point is SentenceTransformers, as for text embedders:

```python
import hf_adapters.st_backend  # Register Spyre backend
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/clip-ViT-B-32", backend="spyre")
text_emb = model.encode(["A cat in the snow"])
image_emb = model.encode(image)  # PIL.Image or a list of images
```

`st_backend` detects dual encoders (models exposing `get_text_features` and
`get_image_features`) and keeps their native HF forwards, so ST routes text and
images to the matching Spyre tower. Text towers have fixed shapes on Spyre, so
pass `processing_kwargs={"text": {"padding": "max_length", "truncation": True,
"max_length": <text max_position_embeddings>}}` to `encode()` (77 tokens for
CLIP, 64 for SigLIP).

The HF API is also supported: load with `AutoSpyreModel` and `AutoProcessor`
(CLIP's processor is stored in the repository's `0_CLIPModel` subfolder; SigLIP's
prepares 384×384 images). `get_text_features` and `get_image_features` return
outputs containing unnormalized `pooler_output` vectors. The joint forward
returns normalized text/image embeddings and similarity logits with the learned
scale (and SigLIP's bias); it is not covered by the Spyre suite.

Both adapters and `hf_siglip_vision.py` share encoder preparation in
`hf_common.py` (`prepare_pre_ln_encoder`, `patch_pre_ln_encoder_forward`,
`patch_cpu_inputs`) on top of its compiled pre-LN blocks. CLIP text
retains causal attention; SigLIP text and both vision towers are bidirectional.
Attention heads and SigLIP's text MLP (4304→4352) are zero-padded
for stick alignment. Encoder blocks run on Spyre; token/patch embeddings,
final norms, projections, and pooling run on CPU.
Compiler-added tokens are masked and cropped before pooling. The adapted
dual-encoder forwards do not expose intermediate hidden states or attention weights.

### Sequence Classification

Encoder models fine-tuned for sequence-level label prediction (sentiment
analysis, topic classification, NLI). The encoder backbone and the
classification head both run on Spyre, so only the `[B, num_labels]` logits are
copied back rather than the full `[B, L, H]` hidden state. Use
`AutoSpyreModelForSequenceClassification`; returns a standard
`SequenceClassifierOutput` with `logits [B, num_labels]` on CPU.

| Model | model\_type | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|--------------|-------------|---------------|-----------|
| DistilBERT base uncased finetuned SST-2 (distilbert/distilbert-base-uncased-finetuned-sst-2-english) | distilbert | 64 | Yes | Yes | Yes | Yes |
| RoBERTa large MNLI (FacebookAI/roberta-large-mnli) | roberta | 64 | Yes | Yes | Yes | Yes |

**CPU Accurate** = per-sequence argmax label matches stock HF exactly; per-sequence
logit cosine ≥ 0.999 vs stock HF on CPU (`test_seq_classification_cpu_accuracy.py`).
**Spyre Runs** = via `test_e2e_seq_classification_compare_spyre.py`;
per-sequence logit cosine ≥ 0.99 and exact label match vs CPU reference.
RoBERTa large MNLI uses `hf_xlm_roberta.py` (shared with the XLM-RoBERTa and reranker adapters); `RobertaConfig` is already registered in `SEQUENCE_CLASSIFICATION_CONFIG_TO_ADAPTER_MODULE_MAPPING`.

### Structured Decisions

Laya combines a ModernBERT encoder with a custom two-layer decision transformer,
variable option scorer, and action head. `hf_adapters.laya_backend.load()` returns the
upstream Laya Agent with its ModernBERT encoder and decision transformer on Spyre. Question-type
embedding, option scoring, action scoring, and Agent orchestration remain on CPU. Install the
optional runtime with `pip install 'hf-adapters-spyre[laya]'`.

| Model | model\_type | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|--------------|-------------|---------------|-----------|
| Laya (`convaiinnovations/laya`) | laya (ModernBERT-large encoder) | 64→128 | Yes (padded) | Yes | Yes | Yes |
| Laya Typed Decisions (`typed-decisions`) | laya (ModernBERT-large encoder) | 64→128 | Yes (padded) | Yes | Yes | Yes |
| Laya Multilingual (`multilingual`) | laya (mmBERT, 768 hidden / 22 layers) | 64→128 | Yes (padded) | Yes | Yes | Yes |

The table's `64→128` dimension applies to the RoPE encoder attention. The non-RoPE
decision-transformer attention runs at its native stick-aligned head dimension of 64.

**CPU Accurate** = option/action argmax matches the upstream Laya forward and
valid-option logit cosine is ≥ 0.998. **Spyre Runs** = the structured-decision comparison
requires valid-option logit cosine ≥ 0.98 plus exact option/action argmax, and
covers sequential inputs and parallel option masks with repeated-call stability.

### Decision Models

Transformers decision models (`XxxForDecision`) score each question from the
backbone's hidden states at its marks. Use `AutoSpyreModelForDecision` and the
model's own `decide`. `hf_qwen3_5_decision.py` runs the Qwen3.5 text decoder as
one readout prefill: full attention over the whole prompt (bidirectional for d3),
and the Gated DeltaNet core on Spyre one stick-sized chunk at a time. The decision
head runs on Spyre; the unused vision tower stays on CPU. Text requests only.

| Model | Backbone | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|----------|---------|--------------|-------------|---------------|-----------|
| d3 nano (`vllm-sr/d3-nano`) | Qwen3.5 2B (qwen3\_5) | 256 | Yes | Yes | Yes | Yes |
| d3.1 nano (`vllm-sr/d3.1-nano`) | Qwen3.5 2B (qwen3\_5) | 256 | Yes | Not run | Yes | Yes |
| d3.1 nano FP8 (`vllm-sr/d3.1-nano-FP8`) | Qwen3.5 2B (qwen3\_5), FP8 per-channel | 256 | Yes | Not run | Yes | Yes |

**CPU Accurate** = option argmax matches stock HF `decide` in fp32, option score
cosine ≥ 0.999. **Spyre Runs** = option argmax matches the CPU reference, score
cosine ≥ 0.99, option probabilities within 0.05.

`vllm-sr/d3.1-nano-FP8` (compressed-tensors, per-channel) is dequantized to bf16
on load like every FP8 checkpoint (see [FP8 checkpoints](#fp8-checkpoints)).
Option scores match stock CPU `decide` on the same checkpoint, with the same
answers for all 3 questions.

### Token Classification (NER)

Encoder models fine-tuned for token-level label prediction (NER, POS, chunking).
The encoder backbone runs on Spyre via the existing adapter, as does the linear
`classifier` head, so only `[B, L, num_labels]` logits leave the device.
Use `AutoSpyreModelForTokenClassification`; returns a standard
`TokenClassifierOutput` with per-token `logits [B, L, num_labels]` on CPU.

| Model | model\_type | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|--------------|-------------|---------------|-----------|
| BERT-base NER (dslim/bert-base-NER) | bert | 64 | Yes | Yes | Yes | Yes |
| RoBERTa-large NER (Jean-Baptiste/roberta-large-ner-english) | roberta | 64 | Yes | Yes | Yes | Yes |

**CPU Accurate** = per-token argmax label matches stock HF exactly; per-token
logit cosine ≥ 0.999 vs stock HF on CPU (`test_token_classification_cpu_accuracy.py`).
**Spyre Runs** = via `test_e2e_token_classification_compare_spyre.py`;
per-token logit cosine ≥ 0.99 and exact label match vs CPU reference.

### Time Series Forecasting

| Checkpoint | model_type | Quantiles | CPU parity | Spyre vs FP32 (max absolute difference) |
|---|---|---|---|---|
| ibm-research/patchtst-fm-r1 | patchtst_fm | 99 | Yes (small config) | 0.0058 |
| ibm-granite/granite-timeseries-flowstate-r1 | flowstate | 9 | Yes (small config) | 0.0301 |

`AutoSpyreModelForTimeSeriesPrediction` looks up the checkpoint's `model_type`
in `TIME_SERIES_ADAPTERS` in `hf_adapters/_adapter_registry.py`. Each entry
pairs an adapter module with a stock prediction class. This lets optional
libraries such as [granite-tsfm](README.md#time-series-forecasting) load
without global Transformers registration. To add a family, implement
`prepare_for_spyre`, register the pair, and add a representative checkpoint
to `TIME_SERIES_MODELS` in `tests/model_registry.py`.

**PatchTST-FM.** The adapter replaces
`backbone.decode_func`. Stock normalization, patch extraction, learned positions
and the forecast head use FP32 on CPU. All 20 bidirectional transformer blocks
run in BF16 on Spyre. After applying positions, the adapter pads to a multiple
of 64 patches, masks the extra queries and keys, then removes the extra patches
before computing quantiles. Attention weights are unavailable.

**FlowState.** All six S5 layers run in FP16 on Spyre for encoder lengths
up to 2,048 steps. At scale 1 this includes `max(0, prediction_length - 24)`
masked steps. Normalization, embedding and the basis decoder stay on CPU.
The adapter uploads the embedded history once and returns the layer states
to CPU after the last layer. It preserves the final layer's shorter time axis.

The adapter discretizes the SSM on CPU and caches one set of transform
tables, projection weights and kernel spectra per model, keyed by encoder
length, sampling scale, device and dtype. Each compiled layer uses real
matrix multiplies for the zero-extended DFT and its inverse. Between them,
it broadcasts one kernel spectrum across the batch for the complex product.
It masks padding after the residual.
Splitting the DFT normalization across both transforms and normalizing each
kernel to unit energy before conversion help control FP16 rounding error.
The kernel gain is folded into the corresponding input projection.

Dense DFT tables grow quadratically. Longer contexts, or direct encoder
calls with per-sample scales, use CPU FFTs between Spyre projections.

The Spyre comparison uses 512 samples of two unit-amplitude signals, including
a gap in one series, and checks 64 future steps for both point predictions
and all quantiles (`tests/spyre/test_e2e_time_series_spyre.py`).

### Speech Recognition (CTC, RNN-T, TDT)

Parakeet speech models turn 16 kHz audio into text with a FastConformer encoder
and one of three decoders. `hf_parakeet.py` runs the encoder on Spyre for all
three: each FastConformer layer is two Spyre graphs around a CPU depthwise
convolution, and the Conv2d subsampling front end and relative-position table
stay on CPU.

Only `model.encoder.forward` is replaced; it returns the stock
`ParakeetEncoderModelOutput` (hidden states and frame mask, on CPU). The stock
model methods call it and run everything else unchanged on CPU:

- **CTC** (`AutoSpyreModelForCTC`): the stock `forward` (CTC head, `logits
  [B, T, vocab]`) and `generate` (greedy CTC token ids).
- **RNN-T / TDT** (`AutoSpyreModelForRNNT`, `AutoSpyreModelForTDT`): the stock
  `get_audio_features`, `forward` and `generate` (encoder projector, prediction
  network and joint: the transducer decoding loop).

The encoder is compiled for fixed 10.24 s windows (1024 mel frames → 128 encoder
frames), batch 1 per pass. Padding inside a window is masked as the stock encoder
masks it (subsampling, attention keys, depthwise-conv input), so short clips
encode as on CPU. Longer audio is cut into windows without overlap, so it has no
attention context across window boundaries and words at a boundary can differ
from the CPU transcript.

| Model | model\_type | head\_dim | Stick Aligned | CPU Accurate | Spyre Compiles | Spyre Runs |
|-------|-----------|---------|--------------|-------------|---------------|-----------|
| Parakeet CTC 0.6B (nvidia/parakeet-ctc-0.6b) | parakeet\_ctc | 128 | Yes | Yes | Yes | Yes |
| Parakeet CTC 1.1B (nvidia/parakeet-ctc-1.1b) | parakeet\_ctc | 128 | Yes | Yes | Yes | Yes |
| Parakeet RNN-T 0.6B (nvidia/parakeet-rnnt-0.6b) | parakeet\_rnnt | 128 | Yes | Yes | Yes | Yes |
| Parakeet RNN-T 1.1B (nvidia/parakeet-rnnt-1.1b) | parakeet\_rnnt | 128 | Yes | Yes | Yes | Yes |
| Parakeet TDT 0.6B v3 (nvidia/parakeet-tdt-0.6b-v3) | parakeet\_tdt | 128 | Yes | Yes | Yes | Yes |

**CPU Accurate** = vs stock fp32 HF on CPU: CTC per-frame logit cosine ≥ 0.995 mean
/ 0.98 min and ≥ 98% greedy-id agreement (`test_ctc_cpu_accuracy.py`); RNN-T/TDT
encoder-feature cosine ≥ 0.999 mean / 0.99 min and identical greedy token
sequences (`test_transducer_cpu_accuracy.py`). Both also check a short, mostly
padded clip against the stock encoder (hidden cosine ≥ 0.999 mean), and the
op-level rewrites are checked one by one (`test_parakeet_rewrites_cpu.py`).
**Spyre Runs** = vs the fp32 CPU reference (`test_e2e_ctc_compare_spyre.py`,
`test_e2e_transducer_compare_spyre.py`): cosine ≥ 0.99 mean / 0.98 min; CTC ≥ 98%
id agreement; transducer tokens within 5% edits of stock (TDT within 10%: its
duration head turns one near-tie flip on the synthetic test tone into several
edits).
Both lanes also transcribe five real English clips from public Hugging Face
datasets (a podcast-style question, a LibriSpeech audiobook line, news with proper
nouns, a short read sentence and conversational speech), each fitting one window: every stock
transcript must be non-empty and match the spoken text, and the adapter's
transcripts must match stock's (CPU: identical; Spyre: word error rate ≤ 0.05 over
all clips), with the cosine checks on those clips as well.

### FP8 checkpoints

`hf_adapters/quantization.py` reads a checkpoint's `quantization_config` and
loads FP8 weights **dequantized to bf16** (or the requested `dtype`), so the
existing adapters run them unchanged: memory and speed match the bf16
checkpoint. There is no option; `load_model_common` passes the dequantizing
`quantization_config` to every load. Supported formats are
`quant_method="fp8"` (Transformers FineGrainedFP8, e.g. 128×128 block scales)
and `quant_method="compressed-tensors"` with float-8 weights (per-tensor or
per-channel scales; needs `pip install 'hf-adapters-spyre[fp8]'`). Other
quantization methods (GPTQ, AWQ, bitsandbytes, fbgemm FP8, NVFP4, integer
compressed-tensors) raise `SpyreUnsupportedModelError`. Static activation
scales (`input_scale`) are ignored: activations stay bf16.

Transformers already dequantizes FineGrainedFP8 on a host with no GPU. For
compressed-tensors it keeps the FP8 weights compressed unless asked, and the
raw FP8 tensors then fail on the copy to the card (`Unsupported DCI data
format conversion ... fp8_143`), so requesting `dequantize=True` is what makes
those checkpoints (RedHatAI `*-FP8` / `*-FP8-dynamic`, Granite FP8, FP8
Qwen3 embedding models) load.

FP8 + tensor parallelism works on Spyre (`tp_plan="auto"`, one rank per card).
Each rank reads only its shard of the FP8 bytes and the matching slice of the
scales (`spyre_tensor_parallel._fp8_scale_shard_slices`), dequantizes it on the
host, and copies the bf16 shard to its card. On 2 cards the FP8 checkpoints
below (block, per-channel, per-tensor) give exactly the 1-card greedy tokens.
`tests/spyre/test_tp_fp8_spyre.py` (2 ranks) covers every scale layout.

| Model | Adapter | Scales | CPU Accurate | Logit cosine vs bf16 sibling | Spyre Runs |
|-------|---------|--------|--------------|------------------------------|-----------|
| Qwen3 0.6B FP8 (`Qwen/Qwen3-0.6B-FP8`) | qwen3 | 128×128 block | Yes | ≥ 0.980 (mean 0.990–0.998) | Yes |
| Qwen3 0.6B FP8-dynamic (`RedHatAI/Qwen3-0.6B-FP8-dynamic`) | qwen3 | per-channel | Yes | 0.996 (1 prompt, measured on Spyre) | Yes |
| Llama 3.2 1B Instruct FP8-dynamic (`RedHatAI/…-FP8-dynamic`) | llama (head\_dim 64→128) | per-channel | Yes | ≥ 0.994 (mean ≥ 0.998) | Yes |
| Llama 3.2 1B Instruct FP8 (`RedHatAI/…-FP8`) | llama (head\_dim 64→128) | per-tensor, static act | Yes | ≥ 0.996 (mean ≥ 0.998) | Yes |
| OLMoE 1B-7B Instruct FP8 (`nm-testing/OLMoE-1B-7B-0924-Instruct-FP8`) — MoE | olmoe (64 experts, top-8) | per-tensor, static act (experts too) | — | 0.996 (1 prompt, measured on Spyre) | Yes |

**CPU Accurate** = `test_adapter_cpu_accuracy.py` greedy text matches stock HF
loading the same FP8 checkpoint. **Spyre Runs** = greedy top-1 matches the CPU
reference over prefill + 4 decode steps (`test_e2e_token_compare_spyre.py`),
5/5 for every row. `tests/spyre/test_fp8_spyre.py` checks every row on the
card: the checkpoint really stores FP8 weights, the card holds bf16, and the
logits stay within cosine 0.99 / KL 0.01 nats of CPU per step and cosine 0.97 /
KL 0.05 of the bf16 sibling. The cosine column compares prompt logits over
four prompts against the unquantized sibling (`"reference"` in
`tests/model_registry.py`); the difference is quantization error, not adapter
error. Ministral-3 (blocked FP8) also goes through this path. See
[docs/fp8.md](docs/fp8.md) for coverage and measurements.

### Historical Spyre Numerical Snapshot (torch-spyre @ 7c6ef99)

Per-layer block comparison (`test_block_cpu_vs_spyre.py`) with random
weights, measured as max absolute diff between CPU and Spyre output:

| Model | Prefill (seq=64) | Decode (seq=1) |
|-------|-----------------|----------------|
| Qwen3 0.6B | 0.01–0.02 | 0.3–5.5 |
| Llama 3.2 3B | 0.07–0.08 | 1.9–6.0 |

At that revision, prefill errors were in the fp16 rounding range and the first
Qwen3 token matched the CPU reference, but decode errors were substantially
larger and caused token drift after the first token. **These decode-divergence
numbers are stale.** They were recorded against the old `torch-spyre @ 7c6ef99`
pin; the dependency now tracks `main` (`pyproject.toml`), and decode has since
been verified working end-to-end on **Granite** and **Qwen3** — both prefill and
decode produce correct tokens. The measurements are retained only as historical
context. The blocking causal test lane requires exact greedy top-1 agreement
with CPU over prefill and four decode steps; Granite, Qwen3, and Gemma 4 E2B/E4B
all pass that check.

## Model Family Coverage

> **Single source of truth.** This section and the Verified Checkpoints
> tables above are the canonical list of adapters and supported models.
> README.md does **not** duplicate them — it links here. When you add an
> adapter or verify a checkpoint, update *only* this file (and the badge
> counts in README.md, noted below).

**Coverage:** 64 adapters · 102 verified checkpoints · 10K+ compatible models.
The 102 verified rows are 49 generative + 1 diffusion LM + 1 speculative-decoding drafter +
1 image classification + 12 vision-language + 18 embedding + 5 multimodal-embedding + 2 sequence classification +
3 structured decisions + 1 decision + 2 token classification + 2 time series forecasting +
5 speech recognition (2 CTC, 2 RNN-T, 1 TDT). Rows marked pending on Spyre are excluded.

`hf_siglip_vision` and `hf_pixtral_vision` are bare vision-tower components
used by VLM adapters and are not included in the adapter count. The three DSpark
speculative-decoding drafter adapters and the XPress drafter adapter are included
in the adapter count.
Granite Vision 4.1 is verified both as a text backbone (generative) and as a full VLM.
`hf_mistral3_vision_mm` covers both the ``mistral`` text-backbone variant
(Mistral-Small-3.1/3.2) and the ``ministral3`` variant (Ministral-3-14B-Instruct-2512,
blocked-FP8, bf16) — both share the Pixtral vision tower; CPU and Spyre verified
(token-exact on CPU, 5/5 top-1 match on Spyre). `hf_gemma4_mm` supports both the encoder-free unified checkpoints and the full
Gemma 4 multimodal architecture. The latter currently runs its stock vision tower
on CPU, then feeds the projected features into the Spyre PLE/KV-sharing or MoE
text decoder (bf16; CPU reference and Spyre verified).

Checkpoints with the same HuggingFace `model_type` can have different
layer types and weight layouts. For example, `granitemoehybrid` covers
attention-only models, dense Mamba-2 hybrids and routed-expert hybrids.
The Granite adapter supports the first two with the dimensions described below.

| Adapter | model\_type | Verified | Also Compatible (same adapter, untested sizes/fine-tunes) |
|---------|-----------|----------|----------------------------------------------------------|
| hf\_llama.py | llama / exaone | 6 | Llama 2 7B/13B, Llama 3 8B, Llama 3.1 8B, Code Llama 7B/13B, Vicuna 7B/13B, OpenChat 3.5 7B, Nous Hermes 2, Solar 10.7B |
| hf\_qwen2.py | qwen2 | 3 | Qwen2 0.5B/1.5B/7B, Qwen2.5 0.5B/3B, Qwen2.5-Coder 0.5B–7B, Qwen2.5-Math 1.5B/7B |
| hf\_granite.py | granite | 3 | Granite 3.3 8B/2B Base, Granite 3.2 8B, Granite 3.1 8B/2B, Granite 3.0 8B, Granite Code 8B/3B |
| hf\_qwen3.py | qwen3 | 2 | Qwen3 1.7B, Qwen3 4B, Qwen3 8B |
| hf\_qwen3\_5.py | qwen3\_5 / qwen3\_5\_text | 2 | Qwen3.5/3.6/3.8 dense variants; DeltaNet on Spyre |
| hf\_qwen3\_5\_vision\_mm.py | qwen3\_5 (image-to-text) | 1 | Stock CPU vision tower and multimodal RoPE over the shared Qwen3.5 hybrid Spyre decoder |
| hf\_qwen2\_5\_vl.py | qwen2\_vl / qwen2\_5\_vl (image-to-text) | 2 | Qwen2-VL 2B Instruct and Qwen2.5-VL 3B Instruct; stock CPU vision towers and shared Qwen2 GQA decoder |
| hf\_qwen3\_vl.py | qwen3\_vl (image-to-text) | 1 | Qwen3-VL 2B Instruct; stock CPU vision tower with DeepStack and shared Qwen3 GQA decoder |
| hf\_qwen3\_5\_moe\_vision\_mm.py | qwen3\_5\_moe (image-to-text) | 1 | Qwen3.5-35B-A3B reuses Qwen3.5 image prefill and the Spyre MoE decoder; vision tower and routers stay on CPU |
| hf\_qwen3\_5\_decision.py | qwen3\_5 (decision models) | 1 | Qwen3.5-backbone `AutoModelForDecision` readouts (d3 family); Gated DeltaNet core on Spyre |
| hf\_qwen3\_5\_moe.py | qwen3\_5\_moe / qwen3\_5\_moe\_text | 1 | Qwen3.5/3.6 35B-A3B variants; DeltaNet on Spyre |
| hf\_qwen4\_moe.py | qwen4\_moe / qwen4\_moe\_text | 1 | Qwen4-35B-A3B text generation |
| hf\_qwen4\_vision\_mm.py | qwen4\_moe (image-to-text) | — | Qwen4-35B-A3B with stock CPU vision and the shared Spyre hybrid MoE decoder; checkpoint parity under validation |
| hf\_qwen3\_vl\_moe\_mm.py | qwen3\_vl\_moe (image-to-text) | 1 | Qwen3-VL-30B-A3B-Instruct with stock CPU vision, DeepStack, and a Spyre MoE decoder |
| hf\_mistral.py | mistral | 2 | Mistral 7B v0.1/v0.2, Mistral 7B Instruct v0.1–v0.3, Zephyr 7B |
| hf\_mistral3.py | mistral3 | 2 | Mistral-Small-3.2 24B, Ministral-3 14B (multimodal text decoder) |
| hf\_ministral.py | ministral | 1 | Ministral-8B Instruct fine-tunes |
| hf\_phi3.py | phi3 | 1 | Phi-3 mini 4k/128k, Phi-3 small 8k |
| hf\_granitemoehybrid.py | granitemoehybrid | 7 | Granite 4.0 Micro; dense Granite 4.0 H with single-group Mamba-2 and NoPE attention (350M, 1B, Micro) |
| hf\_granite\_swa.py | granite\_swa | 1 | Granite 4.1 8B (unverified), Granite 4.1 20B |
| hf\_smollm3.py | smollm3 | 1 | — |
| hf\_lfm2.py | lfm2 | 1 | LFM2 700M/1.2B and dense LFM2 fine-tunes with hybrid convolution/attention layers |
| hf\_gemma4.py | gemma4\_unified / gemma4 (dense + PLE/KV-share) | 4 | Gemma 4 31B (dense). Not 26B-A4B (MoE). |
| hf\_gemma4\_mm.py | gemma4\_unified / gemma4 (multimodal) | 4 | Encoder-free dense unified VLMs plus full-vision PLE/KV-share and MoE variants. Combined MoE+PLE/KV-share remains unsupported. |
| hf\_gemma4\_moe.py | gemma4 (MoE, `enable_moe_block`) | 1 | Gemma 4 26B-A4B (128 experts, top-8 routing). Persistent prefill + shared-storage four-chunk gathered decode. |
| hf\_xpress\_qwen3.py | qwen3 (`Qwen3XPressModel` drafter) | 1 | XPress speculative-decoding drafter: DFlash block backbone (Qwen3-style layers, mixed sliding/full) + causal refiner, block 16, K=6 Jacobi passes, top-C=512. Vocab weights from the target. UIUC-SSAIL/gemma4-26b-a4b-XPress-b16 (Gemma 4 26B-A4B target); same adapter should load UIUC-SSAIL/Qwen3-8B-XPress-b16. Block-propose API (`propose_block`). Spyre (bf16) vs fp32 speculators-math oracle: block-hidden cos 0.9998, base-logit cos 0.9999; ~50 ms per 15-token proposal at top-C=512. |
| hf\_diffusion\_gemma.py | diffusion\_gemma | 1 | google/diffusiongemma-26B-A4B-it. MoE runs on CPU; attention + dense MLP compiled on Spyre. Block-diffusion generate loop. Gated. |
| hf\_gemma3.py | gemma3\_text / gemma3 (dense) | 2 | Gemma 3 4B/12B/27B (text decoder of the multimodal checkpoints); EmbeddingGemma (bidirectional embedder). Not Gemma 3n (PLE). |
| hf\_muse\_glimmer.py | muse\_glimmer (text) | 1 | Muse Glimmer text-decoder fine-tunes with the same gated, sliding/global architecture. |
| hf\_muse\_glimmer\_mm.py | muse\_glimmer (multimodal) | 1 | Muse Glimmer image-to-text checkpoints with the same vision tower and perception projector, sharing the optimized text decoder. |
| hf\_gemma2.py | gemma2 | 1 | Gemma 2 2B and Gemma 2 fine-tunes. |
| hf\_olmo.py | olmo | 1 | OLMo 7B |
| hf\_olmo2.py | olmo2 | 1 | OLMo 2 7B |
| hf\_olmo3.py | olmo3 | 1 | OLMo 3 7B base, Instruct, Think, SFT/DPO, and same-architecture fine-tunes. Head dimensions must be multiples of 128; larger variants must fit in device memory. |
| hf\_olmoe.py | olmoe | 1 | OLMoE-1B-7B-0125 and OLMoE fine-tunes with the same SiLU/no-QKV-clipping configuration |
| hf\_gpt\_oss.py | gpt\_oss | 1 | GPT-OSS 20B and GPT-OSS fine-tunes with the same sink-attention / biased-MoE layout (bf16; MXFP4 checkpoints are dequantized on load) |
| hf\_gpt2.py | gpt2 | 1 | GPT-2 medium/large/xl, DistilGPT-2, Cerebras-GPT (111M–6.7B) |
| hf\_gpt\_neo.py | gpt_neo | 1 | GPT-Neo 1.3B/2.7B, GPT-Neo-style fine-tunes |
| hf\_opt.py | opt | 1 | OPT 350M/1.3B/2.7B/6.7B and OPT fine-tunes |
| hf\_gpt\_neox.py | gpt_neox | 1 | Pythia 160M–12B, GPT-NeoX-20B, Dolly v2, StableLM-base-alpha, other GPT-NeoX-arch checkpoints |
| hf\_granite\_vision.py | granite (text) | 1 | — |
| hf\_granite\_vision\_mm.py | granite4\_vision (multimodal) | 1 | — |
| hf\_siglip\_vision.py | SigLIP vision tower | 1 | SigLIP towers of other VLMs (extracted as a bare `SiglipVisionModel`) |
| hf\_resnet.py | resnet (image classification) | 1 | Stock ResNet convolutions and classifier on Spyre; padded max pool on CPU |
| hf\_clip.py | clip (text/image embeddings) | 1 | sentence-transformers/clip-ViT-B-32; other CLIP ViT dual encoders (openai/clip-vit-base-patch32/16, clip-ViT-B-16, clip-ViT-L-14) |
| hf\_siglip.py | siglip (text/image embeddings) | 1 | Other fixed-resolution SigLIP / SigLIP2 dual encoders |
| hf\_mistral3\_embed.py | mistral3 / ministral3 (bidirectional) | 1 | Nemotron 3.5 Embed 1B, with shared Pixtral vision execution and CPU spatial merger/projector |
| hf\_qwen3\_vl\_embedding.py | qwen3\_vl / qwen3\_vl\_text | 1 | Qwen3-VL-Embedding-2B, with shared Qwen3 text blocks and CPU patch mergers |
| hf\_embeddinggemma2.py | embedding\_gemma2 / embedding\_gemma2\_text | 1 | EmbeddingGemma 2 multimodal encoder: shared Gemma 4 text/vision blocks, projection-only PLE, bidirectional text attention, 768-wide embeddings. Audio and dynamic frontend on CPU. |
| hf\_mistral3\_vision\_mm.py | mistral3 (multimodal) | 2 | Mistral-Small-3.1/3.2 Vision; Ministral-3-14B-Instruct-2512 (ministral3 text backbone, bf16) |
| hf\_pixtral\_vision.py | Pixtral vision tower | 1 | Pixtral towers of Mistral3 Vision checkpoints |
| hf\_bert.py | bert | 3 | BERT-base, BERT-large, RoBERTa-base/large, other BGE/MiniLM variants, BERT NER/POS/chunking fine-tunes |
| hf\_albert.py | albert | 1 | Dense SentenceTransformers models with shared or distinct weight groups and stick-aligned attention heads |
| hf\_distilbert.py | distilbert | 2 | DistilBERT-base fine-tunes (QA, NER, sentiment, other classifier heads) |
| hf\_xlm\_roberta.py | xlm-roberta / roberta / camembert | 3 | multilingual-e5-large, paraphrase-multilingual-mpnet-base-v2, other XLM-R fine-tunes, RoBERTa NER/QA/classifier fine-tunes, CamemBERT sentence-embedding fine-tunes |
| hf\_mpnet.py | mpnet | 1 | multi-qa-mpnet-base-{dot,cos}-v1, paraphrase-mpnet-base-v2, microsoft/mpnet-base, all-mpnet-base-v1 |
| hf\_gte.py | gte / nomic\_bert | 2 | gte-{base,large}-en-v1.5, snowflake-arctic-embed-m-v2.0, nomic-embed-text-v1 fine-tunes with static RoPE. Not `dynamic`-RoPE checkpoints (nomic-embed-text-v1). |
| hf\_modernbert.py | modernbert | 3 | answerdotai/ModernBERT-base, answerdotai/ModernBERT-large, other ModernBERT embed/classifier fine-tunes |
| laya\_backend.py | laya (ModernBERT / mmBERT encoder) | 3 | Root English, bundled typed-decisions, and multilingual checkpoints |
| hf\_patchtst\_fm.py | patchtst\_fm | 1 | Transformer-based PatchTST-FM R1 fine-tunes with the same patch and head layout |
| hf\_flowstate.py | flowstate | 1 | FlowState R1 fine-tunes with the same gated S5 encoder |
| hf\_parakeet.py | parakeet\_ctc / parakeet\_rnnt / parakeet\_tdt | 5 | Other Hugging Face-format `parakeet_ctc` / `parakeet_rnnt` / `parakeet_tdt` checkpoints (same FastConformer encoder; untested). Checkpoints published only in NeMo format (e.g. Parakeet TDT 0.6B v2, TDT 1.1B) do not load through Transformers. |

**Verified** = checkpoints tested in CI (appear in the matrix above).
**Also Compatible** = same `model_type` in HuggingFace config; expected
to work without code changes. Size constraints apply (must fit in
Spyre memory). Gated models require HF token access.


### Qwen hybrid models

Qwen3.5 and Qwen4 share device DeltaNet and MoE expert kernels. Qwen3.5 runs a
64-token prefill chunk through the DeltaNet core 16 rows per Spyre graph call,
and a decode token in one call. Qwen4 steps every token through the decode
graph. Qwen4 supports
text generation with `tokenizer-compat/`; PLE, attention indexing and MoE
routing run on CPU. Multi-token prediction is unsupported.

## Public API

### Generative Auto API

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
```

`AutoSpyreModelForCausalLM` automatically selects the correct adapter based on the model's config type.

### Masked-LM Auto API

`AutoSpyreModelForMaskedLM` loads encoder models through `AutoModelForMaskedLM`.
Calling `model(**inputs)` returns a standard `MaskedLMOutput`. The
bidirectional encoder runs on Spyre and the complete
model-specific MLM head runs on CPU (pinned via `_spyre_cpu_submodules`). Unlike
the other encoder task heads, its `[B, L, vocab]` logits are larger than the
`[B, L, H]` hidden state, so running it on device would grow the device-to-host
copy rather than shrink it.

### Sequence-Classification Auto API

`AutoSpyreModelForSequenceClassification` loads encoder models through
`AutoModelForSequenceClassification`. Calling `model(**inputs)` returns a
standard `SequenceClassifierOutput` with CPU `logits [B, num_labels]`. The
bidirectional encoder and the task head both run on Spyre. For DistilBERT
the two-stage head (`pre_classifier` Linear + ReLU, then `classifier` Linear with
CLS extraction) is wrapped into a single `_DistilBertClassifierHead` so the
`prefill_sequence_classification` call-site is uniform across all adapters.
Same encoder-task constraints apply: right-padded, `input_ids`-based inference
only (no training/loss, no custom embeddings, attentions, or hidden-state collection).

### Extractive Question-Answering Auto API

`AutoSpyreModelForQuestionAnswering` loads through
`AutoModelForQuestionAnswering`. Calling `model(**inputs)` returns a standard
`QuestionAnsweringModelOutput` with CPU `start_logits` and `end_logits`; the
encoder and `qa_outputs` both run on Spyre. Both encoder task APIs are
right-padded, `input_ids`-based inference only and do not currently support
training/loss, custom embeddings, attentions, or hidden-state collection.

### Speech-Recognition Auto API (CTC, RNN-T, TDT)

```python
from hf_adapters import AutoSpyreModelForCTC, AutoSpyreModelForTDT
from transformers import AutoProcessor

# CTC: generate returns greedy token ids
model = AutoSpyreModelForCTC.from_pretrained("nvidia/parakeet-ctc-0.6b")
processor = AutoProcessor.from_pretrained("nvidia/parakeet-ctc-0.6b")
inputs = processor(waveform_16khz, sampling_rate=16000, return_tensors="pt")
text = processor.batch_decode(model.generate(**inputs), skip_special_tokens=True)

# TDT (or AutoSpyreModelForRNNT): the stock transducer generate, encoder on Spyre
model = AutoSpyreModelForTDT.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
processor = AutoProcessor.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
inputs = processor(waveform_16khz, sampling_rate=16000, return_tensors="pt")
out = model.generate(**inputs)
text = processor.batch_decode(out.sequences, skip_special_tokens=True)
```

`AutoSpyreModelForCTC` loads through `AutoModelForCTC`; `AutoSpyreModelForRNNT`
and `AutoSpyreModelForTDT` load through `AutoModelForRNNT` / `AutoModelForTDT`.
All three resolve `dtype` as stock `from_pretrained` does; the encoder layers on
Spyre stay 16-bit. Only `model.encoder.forward` is replaced, so the stock
`forward`, `generate` and `get_audio_features` of each head run unchanged, with
outputs spanning the full input and padded frames masked by HF's own
`_get_output_attention_mask`. Each batch item runs only the 10.24 s windows that
hold its real audio. Inference only: CTC `labels` give the stock loss for
evaluation, with no backward through the Spyre encoder; no per-layer hidden-state
or attention outputs (the encoder raises `SpyreUnsupportedFeatureError`), and no
tensor parallelism.

### Multimodal (image→text) Auto API

```python
from hf_adapters import AutoSpyreModelForImageTextToText

model_path = "ibm-granite/granite-vision-4.1-4b"
model = AutoSpyreModelForImageTextToText.from_pretrained(model_path)
processor = AutoSpyreModelForImageTextToText.load_processor(model_path)

# Build the batch the official way (chat template tokenizes + expands image tokens).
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
```

`AutoSpyreModelForImageTextToText` loads the full VLM via
`AutoModelForImageTextToText`, prepares the towers for their target devices, and attaches a
Spyre-aware `generate` method for full image→text decode. A multimodal config is
registered in both auto-mappings:
`AutoSpyreModelForCausalLM` selects the *text-only* adapter (discards the vision
tower), while `AutoSpyreModelForImageTextToText` selects the *combined* two-tower
adapter. This applies to `Granite4VisionConfig` → `hf_granite_vision_mm`,
`Mistral3Config` → `hf_mistral3_vision_mm`, `Qwen3_5Config` →
`hf_qwen3_5_vision_mm`, `Qwen3_5MoeConfig` → `hf_qwen3_5_moe_vision_mm`,
`Qwen4MoeConfig` → `hf_qwen4_vision_mm`, and `Gemma4UnifiedConfig` →
`hf_gemma4_mm` (the last is encoder-free — a vision projection, not a two-tower
model).

Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, and Qwen4 replace image placeholders
with projected features from their stock CPU vision towers. Temporal, height,
and width positions select rotary frequencies; text decode applies the resulting
offset without shifting KV-cache indices. Qwen2-VL, Qwen2.5-VL, Qwen3-VL, and
Qwen3.5 embed text and insert the matching image features one chunk at a time.
Qwen2-VL and Qwen2.5-VL use contiguous frequency bands and the Qwen2
full-attention decoder; video and sliding-window decoders are not supported.
The stock Qwen2-VL processor requires torchvision (`uv sync --group test`).
Qwen3-VL uses interleaved frequencies and the Qwen3
full-attention decoder, adding DeepStack features at image positions after the
early decoder layers. Its stock processor requires torchvision
(`uv sync --group test`), even for image-only inputs; the adapter does not support video.
Qwen3.5 and Qwen4 use interleaved frequencies and reuse their hybrid text adapters'
64-token prefill chunks and stateful DeltaNet caches. Qwen4 preserves the original
token IDs for per-layer lexical embeddings (PLE), even on image rows.
When a Qwen4 checkpoint provides `tokenizer-compat/tokenizer.json`, including
local copies, `load_processor` pairs that tokenizer with stock image
preprocessing. This path requires torchvision (`uv sync --group test`).
Otherwise it uses stock `AutoProcessor` with `trust_remote_code=False`.
The Qwen3.5 and Qwen4 adapters support image and text prompts, not video.

`Qwen3VLMoeConfig` routes to `hf_qwen3_vl_moe_mm` for image-to-text generation.
It uses the stock CPU vision tower and the same multimodal RoPE and 64-token
prefill chunks as Qwen3.5 and Qwen4. The projected image features replace the
image tokens before the decoder, and the DeepStack features are added at the
same token positions after the corresponding early decoder layers. The decoder
uses full attention and routed experts on Spyre, with top-k routing on CPU.
It accepts image and text prompts, not video.

## How the Adapters Work

### Architecture

Each adapter follows the FMS `eager_spyre` compilation pattern:
compiled block functions with raw tensor KV caches, precomputed
RoPE rotation matrices, fp16 RMSNorm, and a block-padded prefill +
single-token decode generation loop.

```
hf_adapters/
├── hf_common.py          — shared utilities
│   DEVICE, BLOCK_SIZE,
│   PrecomputedRotaryEmbedding, apply_rope_matmul,
│   pad_attention_heads, pad_lm_head,
│   kv_cache_update, build_prefill_mask,
│   build_expansion_mask, load_model_common, generate
├── hf_*.py               — one adapter per model family (see the
│                           Model Family Coverage table above for the full list)
└── __init__.py
```

```
┌───────────────────────────────────────────────┐
│  generate() — Python loop (hf_common.py)      │
│  ┌─────────────────────────────────────────┐  │
│  │  _run_forward() — per-model             │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │  compiled block_forward()         │  │  │
│  │  │  • RMSNorm (fp16, patched)        │  │  │
│  │  │  • QKV projections                │  │  │
│  │  │  • RoPE (matmul, no slicing)      │  │  │
│  │  │  • KV cache update                │  │  │
│  │  │  • SDPA (enable_gqa=True)         │  │  │
│  │  │  • Output projection              │  │  │
│  │  │  • MLP (SwiGLU)                   │  │  │
│  │  └───────────────────────────────────┘  │  │
│  │  x N layers                             │  │
│  │  Final RMSNorm + LM head                │  │
│  └─────────────────────────────────────────┘  │
│  Token selection (CPU) + buffer management    │
└───────────────────────────────────────────────┘
```

### Deviations from Stock HuggingFace Transformers

#### 1. RoPE: Precomputed Rotation Matrices

| Stock HF | Adapter |
|---|---|
| `*RotaryEmbedding.forward()` | `PrecomputedRotaryEmbedding` |
| sin/cos computed every forward call | Precomputed once on CPU, cached as `[S, 2, 2, D/2]` rotation matrices |
| `rotate_half()` + slices | `apply_rope_matmul()` — reshape to `[B, L, H, 2, D/2]`, broadcast multiply, sum |
| `(cos, sin)` tuple output | `selected_freqs` tensor `[B, L, 2, 2, D/2]` |

**Why:** Spyre has no `sin`/`cos` ops and `aten.slice.Tensor` falls
back to CPU inside compiled graphs.

#### 2. RMSNorm: Stock HF

Standard RMSNorm is **left as stock HuggingFace** — no patching. torch-spyre PR #2927
(`FP32_TO_DL16` ElementArrangement + layout propagation) and PRs #5484 / #5495 lower stock HF's fp32-upcast
pattern (`x.float() → pow(2).mean(-1) → rsqrt → mul → weight * result.to(dtype)`)
on-device, so the numerically-stable fp32 variance reduction that stock HF uses runs
on Spyre and matches HF exactly.

| Stock HF | Adapter |
|---|---|
| `RMSNorm` inside decoder layers | Unchanged; runs inside the compiled block (`_make_compiled_block`), so #2927's fp32-upcast lowering applies |
| Final `backbone.norm` (default) | Unchanged stock module; called directly in eager PyTorch as `get_backbone(model).norm(h)` |

**Why:** With upstream EA fixes (#5484, #5495) merged, stock RMSNorm executes eagerly on Spyre
without requiring `torch.compile` wrapping for the final norm. Per-layer norms remain traced inside
the compiled blocks.

**Granite 4.0 H** compiles the stock final norm in place on the model
instance. This replaces eight individual eager Spyre graphs per input
shape with one while preserving HF's fp32 variance reduction.

**Gemma 2 / Gemma 3** use stock HF's unit-offset RMSNorm (`1.0 + weight`) in
compiled blocks and at the eager final norm. This path was validated in fp16
and bf16 on torch-spyre `7aa42a7a`. Gemma 4's model-specific RMSNorm patch is
separate and remains in place.

#### 3. LM Head Weight: Padded

| Stock HF | Adapter |
|---|---|
| Vocab dim as-is from model config | Padded by `pad_lm_head()` to a stick-aligned, *smooth* vocab |

**Why:** the LM head is a `batchmatmul X[M,K] @ W[K,N]` (K=hidden,
N=padded_vocab) whose weight sticks on N: physical layout
`[N/64 sticks, K, 64]`. Work division splits the stick dim across
cores; if the stick count `N/64` has a large prime factor, that
factor is left indivisible on one core, whose per-core span
`lpf * hidden * 64 * dtype_bytes` then exceeds the **256 MB EAR
limit** and the bundler aborts (`dxp_standalone --bundle` SIGABRT in
`sdsc_fused_bmm_transpose_unsqueeze`). `pad_lm_head()` rounds vocab
up to a stick boundary and adds sticks until the count is smooth
enough that this span fits — e.g. Qwen2.5-7B `152064 → 2376 = 2³·3³·11`
(fine), but `151936 → 2374 = 2·1187` would leave residual 1187
(≈297 MB at hidden 2048) so it bumps to `2375 = 5³·19`. Bumps are
tiny (most models pad by 0–64 rows); the single-kernel LM head is
kept (no per-token decode cost). This now covers even the large-vocab
models that motivated the chunked LM head (Phi-4 200K verified on
Spyre with a single smooth head) — see below.

#### 4. Decoder Layers: Custom Compiled Blocks

| Stock HF | Adapter |
|---|---|
| `*DecoderLayer.forward()` | `block_forward()` — plain function closure wrapping the same weights |
| `DynamicCache` Python object | Raw tensor lists passed as function args |
| `torch.cat` inside `DynamicCache.update()` | Pre-allocated cache; indirect scatter (`index_copy_` via `cache_index`) |
| Not compiled by default | `torch.compile(block_forward, dynamic=False)` |

**Why:** `DynamicCache` causes graph breaks in `torch.compile`. Raw
tensor args trace cleanly. The KV-cache indirect-scatter write
(`index_copy_`) must execute inside the compiled graph to produce Spyre
device code.

#### 5. Generation Loop: Custom Implementation

| Stock HF | Adapter |
|---|---|
| `GenerationMixin.generate()` | `generate()` in `hf_common.py` |
| Token-by-token with dynamic cache growth | Block prefill, then single-token decode steps into a fixed-size cache |
| Right-padded or unpadded prompts | Left-padded to multiple of 64 |
| Grows by 1 per token | Cache pre-allocated to max length; one slot written per decode step |
| Full sampling, beam search, etc. | Greedy + top-k sampling, per-token timing |

**Why:** Spyre requires fixed static shapes with indirect-scatter KV
cache updates. HF's generate has dynamic shapes and DynamicCache
incompatible with static-shape compilation.

#### 6. Attention Mask: Built Externally

| Stock HF | Adapter |
|---|---|
| `create_causal_mask()` using `torch.tril` | `build_prefill_mask()` / `build_expansion_mask()` on CPU |
| Model dtype (may be float32) | Always `float16` |
| On-device | Built on CPU, moved to Spyre |

**Why:** `torch.tril` is not supported on Spyre. Masks must be
`float16` (Spyre's native dtype).

#### 7. Embedding: No Change Required

HF's `nn.Embedding` automatically falls back to CPU via
torch-spyre's fallback mechanism. The result is transparently
transferred to the Spyre device. No adapter code needed.

### What Works As-Is (No Patching)

These HF Transformer components run natively on Spyre without
modification:

| Component | HF Class/Function | Spyre Support |
|---|---|---|
| Linear projections | `nn.Linear` | Native matmul |
| MLP activation | `nn.SiLU` (SwiGLU) | Native `silu` |
| Embedding multiplier | scalar-tensor mul | Native |
| Residual multiplier | scalar-tensor mul | Native |
| Logits scaling | tensor-scalar div | Native |
| SDPA | `F.scaled_dot_product_attention` | Decomposed by torch-spyre |
| GQA head expansion | `enable_gqa=True` | SDPA decomposition |
| Embedding lookup | `nn.Embedding` | CPU fallback (automatic) |

### Model-Specific Adaptations

| Feature | Granite 3.3 | Granite Vision 4.1 | Qwen3 | Granite 4.0 | Granite 4.1 SWA | SmolLM3 | Llama | Qwen2 | Mistral | Phi-4 mini | OLMo | OLMo2 | Gemma 3 | Gemma 4 |
|---------|------------|-------------------|-------|-------------|-----------------|---------|-------|-------|---------|-----------|------|-------|---------|---------|
| Embedding multiplier | Yes | Yes | No | Yes | Yes | No | No | No | No | No | No | No | Yes | Yes |
| Residual multiplier | Yes | Yes | No | Yes | Yes | No | No | No | No | No | No | No | No | No |
| Logits scaling | Yes | Yes | No | Yes | Yes | No | No | No | No | No | No | No | No | No |
| Q/K RMSNorm | No | No | Yes (per-head) | No | No | No | No | No | No | No | No | Yes (flattened) | Yes (per-head Q/K) | Yes (per-head Q/K/V) |
| Fused QKV split | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No |
| Fused MLP split | No | No | No | Yes | No | No | No | No | No | Yes | No | No | No | No |
| NoPE layers | No | No | No | No | No | Yes | No | No | No | No | No | No | No | No |
| Partial RoPE | No | No | No | No | No | No | No | No | No | Yes | No | No | No | Yes (global layers) |
| Sliding-window layers | No | No | No | No | Yes (alternating) | No | No | No | No | No | No | No | No | No |
| Head-dim padding | 2B only | Yes (64→128) | No | Micro only (64→128) | No | No | TinyLlama | No | No | No | No | No | No | No |
| Custom model loading | No | Yes (safetensor remap) | No | No | No | No | No | No | No | No | No | No | No | No |
| Attention scaling | `config.attention_multiplier` | `config.attention_multiplier` | `head_dim**-0.5` | `config.attention_multiplier` | `config.attention_multiplier` | `head_dim**-0.5` | `head_dim**-0.5` | `head_dim**-0.5` | `head_dim**-0.5` | `head_dim**-0.5` | `head_dim**-0.5` | `head_dim**-0.5` | `query_pre_attn_scalar**-0.5` | `1.0` (unscaled) |
| Norm type | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | RMSNorm (pre) | LayerNorm (pre, no weight) | RMSNorm (post) | RMSNorm (sandwich) | RMSNorm (sandwich) |

**Partial RoPE** (Phi-4): `PartialPrecomputedRotaryEmbedding` pads
the rotation matrix with identity `[[1,0],[0,1]]` entries so
`apply_rope_matmul` operates on full `head_dim` without slicing.
Avoids stickify non-zero offset assertion.

**Chunked LM head** (`chunk_lm_head`, currently unused): fallback that
splits the head into N smaller `nn.Linear` chunks along the vocab dim
(run separately, cat on CPU) to shrink the per-core span when even a
smooth-padded single head can't fit the 256 MB EAR limit. No current
model needs it — every supported vocab (incl. 200K–262K Phi-4 / Gemma,
verified on Spyre) fits a single smooth-padded head via `pad_lm_head()`
(see LM Head Weight above), which avoids the per-token dispatch + D2H
cost of chunking. Kept as the escape hatch for future models.

**Granite 4.0 H** interleaves 28 (350M) or 36 (1B and Micro) Mamba-2
layers with four attention layers without positional embeddings. The
attention layers use the regular KV cache and skip RoPE. Each Mamba layer instead caches three
convolution inputs and a fixed-size recurrent state per sequence
(`[heads, 64, 128]`). The convolution, selective update, gated RMSNorm and
projections run on Spyre. The recurrent state crosses graph boundaries
as high and low FP16 parts.

Prefill uses one structured state space duality (SSD) graph per Mamba
layer per 64-token chunk. A causal decay matrix weights interactions
within the chunk. The graph adds the preceding state's contribution
and uses the last row of the decay matrix to compute the next state.
It writes the convolution history and recurrent state into the shared
cache tensors before returning. Embedding lookup, scaling and query
validity share a separate graph; the layout conversion stays outside.
Matrix products use FP16 on Spyre; decay and state accumulation use
FP32. During single-token decode, each Mamba layer compiles the input
projection, recurrence, both cache writes, output projection and MLP
into one graph.

Left padding is masked before projection and after the biased convolution.
The 350M models use 32-wide Mamba heads. At preparation time the adapter
duplicates each gate and input channel, convolution filter and normalization
weight to fill 64-wide sticks. This preserves the mean square for the gated
RMSNorm. The output projection discards the duplicate channels.

On torch-spyre `48459455`, 350M, 350M Base, 1B, Micro and Micro Base
matched stock HF top-1 at prefill and four greedy decode steps, and passed
the two-prompt batching comparison. 1B Base matched all five token checks
but failed batching: in BF16 the period and comma after “Paris” tied in
batch 2. Tiny and Small require routed experts and are unsupported.

**Fused weight split** (Phi-4, Granite 4.0): QKV/gate_up_proj split
into separate linears at prepare time. Avoids stickify non-zero
offset assertions.

**Head-dim padding** (Granite 2B, TinyLlama, Granite Vision, Granite 4.0 Micro): `pad_attention_heads()`
zero-pads Q/K/V/O projections and RoPE freqs from 64→128 so
D/2 = 64 (one stick). Q/K use interleaved padding per RoPE
`[2, D/2]` group; V/O use simple end-padding. Granite 4.0 Micro has
`hidden_size=2560` / `num_attention_heads=40` → `head_dim=64`, which requires
the same 64→128 padding as the other sub-stick models; the 1B variant
(`head_dim=128`) needs no padding.

**Custom model loading** (Granite Vision): The text backbone weights
are extracted from a multimodal checkpoint (vision+text) via safetensor
key remapping (`model.language_model.*` → `model.*`) into a standard
`GraniteForCausalLM`. No `trust_remote_code` required. Vision encoder
and projection layers are discarded — only the text backbone runs on
Spyre.

**OLMo LayerNorm** (OLMo): Uses weight-free `OlmoLayerNorm` (no
learnable parameters). Custom patch keeps it in fp16 on Spyre.

**Post-norm + Q/K RMSNorm** (OLMo2, OLMo3): Norm applied after attention/MLP
output, before residual add (not pre-norm). Q/K RMSNorm on flattened
projections before reshape and RoPE.

**Interleaved sliding attention** (OLMo3): Reuses OLMo2's compiled block
unchanged. Three sliding layers alternate with one full-attention layer in
the 7B checkpoints. The shared `add_causal_sliding_window_band` narrows the
base causal/padding mask to 4096 keys for sliding layers, using cache-slot
coordinates so left-padded and chunked prompts retain the correct window.
Full-attention layers keep the base mask. Each layer type has its own
`PrecomputedRotaryEmbedding`, populated through `InvFreqShim` from HF's
frequencies and attention scaling: default RoPE for sliding layers and
YaRN for full-attention layers. KV caches keep the full history.

**Attention sinks** (GPT-OSS): each query head owns a learned scalar logit
(`self_attn.sinks`) that joins the softmax denominator but has no value row.
`scaled_dot_product_attention` cannot express this, so attention is explicit:
`p = exp(s - m) / (sum(exp(s - m)) + exp(sink - m))` with `m = max(max(s), sink)`.
This equals dropping the sink column after a softmax over `[scores, sink]`, never
materializes the concatenation, and stays finite on fully masked rows. Prefill
runs one 4-D matmul per KV head over its query group (the Gemma 2 pattern);
decode reshapes the head axis to `[kv_heads, groups]` and runs a single matmul,
because slicing the query-head axis yields an offset stick layout that Spyre
rejects at decode (`batchmatmul ... stick expression with offset`), while
merging heads into the query-length axis during prefill yields an unsupported
`8*d0 + d1` stick expression. The generator hands decode masks expanded to one
row per query head, which is what makes the `[kv_heads, groups]` split line up.

**Biased MoE with SwiGLU-OAI** (GPT-OSS): experts carry gate/up/down biases and
store gate and up interleaved in one `gate_up_proj` (`[E, H, 2I]`). `prepare_for_spyre`
de-interleaves them (`[..., ::2]` gate, `[..., 1::2]` up) into persistent
`gate_proj`/`up_proj`/`down_proj` pools in `[E, contract, free]` layout and keeps
the biases as `[E, 1, N]` so they broadcast against `[rows, 1, N]`
activations. The activation is `(clamp(up, ±limit) + 1) * gate * sigmoid(alpha * gate)`
with `gate` clamped above at `limit` (`alpha=1.702`, `limit=7.0`). The router has a
bias and softmaxes only its top-k logits, so prefill takes a full softmax, keeps the
selected entries and renormalizes (the shared normalizer cancels). The shared
`moe_*` helpers do not cover biases or this activation, so the expert math lives in
`hf_gpt_oss.py` over the same pool layout and the shared prefill/decode tiling
scaffolding. Batched decode (`T > 1`) compiles each token's routed gather as its
own single-token region and concatenates the results, for the same
`floor(row/top_k)` stick-coordinate reason as Gemma 4 MoE; the router matmul still
runs once over the whole batch, because feeding it a sliced row gives the matmul an
offset input layout that Spyre rejects.

**Alternating sliding-window / full attention** (GPT-OSS): layers follow
`config.layer_types`. Full-attention layers use the causal mask as built by the
generator; sliding layers add the band via `add_causal_sliding_window_band`
(window 128).

**Local/global attention + dual-theta RoPE** (ModernBERT): A pre-norm
RoPE encoder. Every `global_attn_every_n_layers`-th layer uses full
bidirectional attention with a high RoPE theta (160000); the rest use
local sliding-window attention (`±sliding_window` band) with a low
theta (10000). The adapter precomputes one `PrecomputedRotaryEmbedding`
per theta and builds both masks once per forward (the local mask is the
global mask intersected with the band via `add_sliding_window_band`),
selecting per layer by `layer.attention_type`. Fused `Wqkv` is split
into padded q/k/v (head_dim 64→128, like all-MiniLM); MLP is GeGLU
(`Wo(act(input) * gate)` from a single `Wi`). Layer 0's `attn_norm` is
`Identity` (the embedding LayerNorm already normalized the input). No
biases by default.

**Sliding/global attention** (Gemma 3): `hf_gemma3.py` alternates sliding
(local, θ=1e4) and full (global, θ=1e6) attention, with full rotary on both
and a **single** `head_dim` (one KV-cache shape). Beyond a plain RoPE decoder
it adds: a four-norm "sandwich" layer, per-head Q/K RMSNorm, scaled word
embedding, a smooth-padded LM head (262K vocab), unit-offset RMSNorm
(`x * (1 + weight)`), and attention scaled by `query_pre_attn_scalar ** -0.5`
(not `head_dim ** -0.5` in general — 27B has `head_dim=128`,
`query_pre_attn_scalar=168`). `final_logit_softcapping` is `None` on published
Gemma 3 but applied if present. The Gemma 3n on-device variant is a separate
model type and not supported.

The same adapter serves **EmbeddingGemma**, a bidirectional embedder
(`use_bidirectional_attention=True`): the base mask becomes bidirectional (read
in `prefill_embed`) and the sliding layers use a symmetric `±window` band
(`_add_bidirectional_sliding_window_band`) instead of the causal one. It is
bf16-native — fp16 overflows the residual stream (stock HF NaNs in fp16 too) —
so its RoPE freq cache is matched to bf16 via the explicit `set_rope_dtype`
propagation, which handles Gemma's per-layer-type dict of RoPE modules.

**Muse Glimmer text decoder:** `hf_muse_glimmer.py` provides the shared decoder
for `AutoSpyreModelForCausalLM` and the combined image-to-text adapter
`hf_muse_glimmer_mm.py`. Both load the stock `MuseGlimmerForConditionalGeneration`.
Its 52-layer decoder reuses Gemma 3's sandwich-norm
blocks and sliding/global cache driver, plus the shared generation, RoPE,
KV-cache, and LM-head utilities. The repeating pattern is three local layers
(window 2048, RoPE theta 500000), then one global layer without RoPE. The native
128-wide heads need no padding. Muse Glimmer adds weightless embedding and Q/K
normalization, a query multiplier, and a sigmoid gate before the attention output
projection. Logits are multiplied by `output_multiplier` before the tanh softcap.
Requests whose full generation cache fits within the sliding window use ordinary
SDPA; larger requests use compact anchored caches with native SWA for prefill.
Single-token decode uses grouped matmuls and fp32 softmax over the compact cache,
with the runtime mask enforcing the sliding window and padding. All paths make Q
contiguous and apply the gate in head layout inside one compiled decoder graph.
Embeddings use the decoder's linear-output device layout, allowing Dynamo to
reuse the same compiled graph for the first and subsequent structurally identical
layers.
For causal-LM and Muse VLM generation, prompts longer than 512 real tokens default to
512-token prefill chunks to bound compilation, while short prompts retain
64-token alignment. The adapter sets `_spyre_default_prefill_chunk_size`; the common
`generate()` method resolves the policy for each request. Explicit
`prefill_chunk_size` kwargs or generation configuration take precedence;
explicitly passing `prefill_chunk_size=None` requests one-shot prefill. Stock Muse
norms preserve fp32 accumulation; no class-wide Gemma norm patch is applied.
Image/video placeholder input embeddings are mapped to token zero, as in the
stock conditional model, without changing their output logits. Attention, gating,
and the MLP execute on Spyre. Image-to-text generation injects projected image
features at the placeholder positions before running this same decoder.

**Dual head_dim + proportional RoPE** (Gemma 4): `hf_gemma4.py` is Gemma 3
plus its hardest features, targeting the dense decoders (12B / 31B) and the
E2B / E4B variants. The sliding and global layers use a different `head_dim`
each — sliding keeps full rotary over `head_dim`, global uses *proportional* RoPE
(`partial_rotary_factor=0.25`, θ=1e6) over `global_head_dim` (the NoPE tail is
zero frequencies, so the identity-rotation path applies). The two head_dims
give two KV-cache shapes per model (`model._spyre_kv_shapes`). It further adds
per-head V-norm (Q/K/V RMSNorm), a per-layer scalar, K==V projection sharing
on global layers, unscaled attention (`scale=1.0`), and final-logit
softcapping. E2B / E4B additionally use per-layer embeddings and trailing
KV-sharing layers; each PLE slice is copied into fresh offset-zero storage
before crossing a compiled-block boundary, including singleton decode steps.
This is a small PLE copy, not a KV-cache copy. The MoE 26B-A4B variant uses the
dedicated `hf_gemma4_moe.py` adapter, which shares this attention-side setup.

**Learned absolute positions + Conv1D** (GPT-2): `hf_gpt2.py` is the first
non-RoPE decoder — positions come from a learned `wpe` table added to `wte`, so
the block's `selected_freqs` is ignored and `prepare_for_spyre` sets no
`_spyre_rope`. Norms are pre-norm `nn.LayerNorm`, run as-is in the compiled
block. The weights ship as HF `Conv1D` (`y = x @ W + b`, the transpose of
`nn.Linear`); every `Conv1D` is rewritten to `nn.Linear` for the Spyre matmul
layout, and the fused `c_attn` is split into separate q/k/v. Backbone at
`model.transformer`, `wte`↔`lm_head` untied (different Spyre layouts), and the
config's `n_head`/`n_embd`/`n_layer` names mean KV shapes are set explicitly
(MHA). `head_dim=64` needs no padding (the `head_dim/2 >= 64` rule is
RoPE-matmul specific). `_run_forward` crops logits to the true vocab —
`pad_lm_head`'s zero-weight rows produce logit 0, which can outrank real fp16
logits and be argmax-selected into an out-of-vocab id. The `gelu_new` MLP
keeps stock HF's activation: torch-spyre lowers `torch.pow(x, 3.0)` natively
(torch-spyre #4479).

**Learned absolute positions, `nn.Linear`** (GPT-Neo): `hf_gpt_neo.py` shares
GPT-2's shape — non-RoPE pre-norm MHA, learned `wpe` table, the same stock
`gelu_new` MLP (native `torch.pow(x, 3.0)` lowering), and `make_decoder_block`. It
differs only in weight layout: GPT-Neo already uses `nn.Linear` everywhere (no
`Conv1D` rewrite) with separate `q_proj`/`k_proj`/`v_proj` (no fused `c_attn`).
The attention nests at `layer.attn.attention` (output `out_proj`), it omits the
`1/sqrt(head_dim)` scale (`scale=1.0`), and its stock alternating global/local
attention runs as full causal on Spyre. `head_dim=64` needs no padding.

**Learned absolute positions + pre/post-LN** (OPT): `hf_opt.py` uses the same
non-RoPE MHA block with OPT's separate `nn.Linear` Q/K/V/output projections and
decomposed `fc1` → activation → `fc2` FFN. Position ids index OPT's learned
embedding through its built-in Fairseq `+2` offset. The adapter preserves the
stock attention operation order by multiplying Q by `1/sqrt(head_dim)` before
SDPA and passing `scale=1.0`. It follows `do_layer_norm_before`, covering both
the usual pre-LN checkpoints and post-LN OPT-350M, and handles 350M's
`word_embed_proj_dim != hidden_size` through `project_in` / `project_out`.
MHA KV shapes are explicit, sub-stick heads are zero-padded when needed, and
LM-head padding is cropped back to the true vocabulary. OPT 125M is verified
CPU-token-exact and 5/5 top-1 on Spyre across prefill plus decode.

**Partial RoPE + parallel residual + fused QKV** (GPT-NeoX): `hf_gpt_neox.py`
covers GPT-NeoX / Pythia (also Dolly v2, StableLM-base-alpha). It is a
**partial**-RoPE model — only `partial_rotary_factor` of `head_dim` rotates
(Pythia: 16 of 64), so the Q/K projections (and their bias) are permuted to
align HF's `rotate_half` pairing with `apply_rope_matmul`. Since
`head_dim/2 = 32 < 64`, head_dim is stick-padded 64→128 (interleaved Q/K,
end-padded V, input-padded `dense`) with the attention scale held at the
original head_dim. The **fused `query_key_value`** has a per-head interleaved
layout (`[q_h,k_h,v_h]` per head), so `_split_fused_qkv` is GPT-NeoX-specific.
The block uses a **parallel residual**: attention and MLP both read the same
pre-norm state and sum into the residual together. `nn.LayerNorm` and exact
`gelu` need no patching. Backbone at `model.gpt_neox`
(`embed_in`/`layers`/`final_layer_norm`); LM head is `embed_out`.

### Multimodal VLM Path (vision tower + text decoder)

Combined adapters connect a vision frontend to a causal text decoder and the
shared generation machinery.

**Muse Glimmer** (`hf_muse_glimmer_mm.py`): runs Muse's vision encoder and
perception projector, scatters image features into normalized text embeddings,
then uses the shared Muse/Gemma 3 decoder and generation/cache machinery.
The image encoder runs once during prefill; subsequent steps decode text.
The shared `_generate_image_text_to_text()` entry point binds `_prefill_forward()`
for every VLM adapter. Muse's hook embeds text and encodes/scatters images once,
then calls its internal backbone for each chunk and projects the requested final
rows. The generation wrapper does not call Muse's embedding or backbone helpers.
The shared loop passes chunk size and mask construction explicitly through the
typed `PrefillContext` argument. Muse does not infer chunking from tensor
attributes or depend on the shared runtime's private mask-builder class.
The VLM API accepts `pixel_values` and `image_grid_thw` together, or text inputs
alone. Text-only calls use the same optimized decoder and chunk policy. Image
calls encode and scatter image features once into the normalized prompt, then
run decoder prefill in 512-token chunks when the prompt exceeds 512 real tokens.
Short prompts retain 64-token alignment. Explicit `prefill_chunk_size` overrides
are supported, including `None` for one-shot prefill; only the last prefill token
is projected through the LM head.

Muse Glimmer 1.5 keeps the same text decoder and vision tower. Its
`use_ij_pos_encoding` flag samples the learned position table at (height, width)
instead of (width, height).
Vision blocks use window or per-image full attention, spatial RoPE with Muse's
`[width, height, width, height]` ordering and +1 position offset, and GELU MLPs.
GELU is evaluated on inputs clamped to [-10, 10] because native Spyre GELU is
non-finite for `|x| >= 2048`.
Rotary products and sums preserve stock fp32 arithmetic before casting to bf16.
Q/K/V/O heads are padded from 96 to 128 while preserving the original attention
scale. Matching layers share a compiled executor with explicit weight inputs.
The 1176-wide patch projection, positional interpolation, window metadata,
unpermutation, and pixel shuffle run on CPU; encoder blocks, final vision norm,
and the perception projector run on Spyre. Local CPU checks cover single and
multiple images, a mixed image/text batch, text-only VLM generation, and requested
prefill logits against stock Hugging Face.

**SigLIP vision tower** (`hf_siglip_vision.py`): a **pre-LN, bidirectional,
no-RoPE, no-KV-cache** ViT encoder over a fixed patch sequence (Granite Vision
4.1: 384/16 → 576 patches = 9·64, stick-aligned). Built with
`make_vision_encoder_block` (the pre-LN counterpart of the BERT-style post-LN
`make_encoder_block`) and driven by `prefill_vision` → `vision_backbone_forward`.
SigLIP-specific Spyre adaptations:

- **Head-dim padding 72→128.** `head_dim = 1152/16 = 72` (`D/2 = 36 < 64`), so
  Q/K/V/O are zero-padded to the next stick multiple with the SDPA scale held at
  `1/sqrt(72)`. (The RoPE-matmul rule doesn't apply — SigLIP has no RoPE — but the
  reshape/SDPA still want a stick-aligned head_dim.)
- **MLP intermediate padding** (`_pad_vision_mlp`). SigLIP's `intermediate_size`
  (4304 for Granite Vision 4.1) is *not* a stick multiple, so the `fc2` matmul's
  contraction (K) dim is stick-misaligned and the compiler aborts in DDL
  conversion (`_extend_matmul_k_to_padded: could not identify K symbol` →
  `Could not find any suitable dimension mapping` → `dxp_standalone` SIGABRT).
  Unlike `hidden_size` (residual stream — can't pad), the FFN intermediate is
  private, so `fc1` out-rows/bias and `fc2` in-cols are zero-padded to a stick
  boundary (4304→4352 = 68·64). Bit-exact: the extra activations are zero and
  multiply zero `fc2` columns. (Same reasoning as head-dim/LM-head padding, now
  applied to the FFN width.)
- **Conv2d patch embed runs on the tower's device.** torch-spyre lowers
  `nn.Conv2d` through its BMM decomposition (torch-spyre #3510), without the
  former CPU im2col fallback (#5642), including 16x16 patch kernels. The patch
  embedding and learned position addition read the tower's live modules, so
  pixels follow the convolution weight's device/dtype and no CPU weight snapshot
  is kept. HF's `"valid"` padding is passed as the equivalent `(0, 0)` because
  the eager backend mishandles the string spelling. The SigLIP dual encoder
  (`hf_siglip.py`) pins `vision_model.embeddings` to CPU, so its patch embedding
  still runs there.

**Combined two-tower adapter — Granite** (`hf_granite_vision_mm.py`): runs the
Spyre SigLIP tower, projects/packs its features, splices them into the
text-embedding stream at `<image>` positions, and runs the Granite text decoder
(reusing `hf_granite`'s compiled block + the shared `generate`/KV machinery,
embedding-driven so prefill can carry the image injection). Granite Vision 4.1
uses a multi-layer **deepstack + spatial** injection: several vision layers and
spatial offset groups are projected by their own Blip2-QFormer projectors and
**summed** into the image-token positions before the mapped decoder layers
(`_inject_deepstack`). Multimodal-specific Spyre adaptations:

- **Projectors + `image_newline` stay on CPU.** The Blip2-QFormer projectors and
  `pack_image_features` are stock CPU modules (vision features are moved to CPU
  first); the blanket device move is undone for them before use.
- **Deepstack injection scattered on CPU** (`_inject_deepstack`). Stock does
  `h.masked_scatter(mask, h[mask] + features)`; on Spyre the image slots are zeroed
  at embed time, so the injection is `h + additive` where `additive` is `features`
  scattered into image positions on CPU (the bool `mask.sum()`, boolean indexing,
  and `masked_scatter` don't lower on Spyre — same doctrine as the gemma3/common
  mask-band helpers, which build int/bool work on CPU and return a device float).
  Image-slot zeroing uses an elementwise `* keep` multiply, not `masked_fill_`
  (which doesn't lower either).
- **Token-embedding gather follows the table's device** — `embed_tokens` lives on
  Spyre after the move, so prefill ids are moved to the table's device (matching
  the decode step), then masking happens on-device.

**Pixtral vision tower** (`hf_pixtral_vision.py`): a **pre-LN, bidirectional,
2D-RoPE** ViT encoder used by Mistral3 Vision checkpoints. Key differences from
the SigLIP tower:

- **2D RoPE.** Pixtral encodes patch positions with a 2D `(row, col)` meshgrid
  mapped through a pre-computed `[max_patches, head_dim]` `inv_freq` table.
  Stock applies it via `rotate_half` (slices along head_dim — Spyre-incompatible).
  The adapter converts the per-image position ids into `[P, 2, 2, D/2]`
  rotation matrices at prepare time via `_build_pixtral_rope_matrices` and applies
  them with `apply_rope_matmul` (no slicing). The rotation matrices are re-built
  per image at inference time (shape `P` varies) from the snapshotted `inv_freq`.
- **Block-diagonal attention mask.** When multiple images are batched into one
  sequence, each image's patches attend only within that image. Built on CPU as an
  additive fp16 mask (`_build_block_attn_mask`) and moved to Spyre.
- **SwiGLU MLP** (`gate_proj` × `up_proj` → `down_proj`), unlike SigLIP's GELU-tanh
  two-layer MLP. No MLP intermediate padding needed (`intermediate_size=4096` is a
  multiple of 64).
- **`PixtralRMSNorm`** (pre-LN on both attention and MLP sub-layers) left as stock HF:
  the per-block norms run inside the compiled blocks, where PR #2927 lowers the
  fp32-upcast pattern (`ln_pre` runs eagerly on the tower's device in the
  patch-embed step; the tower has no eager final norm).
- **Head-dim padding 64→128** (`_pad_pixtral_heads`). Pixtral's default
  `head_dim = 1024/16 = 64` (`D/2 = 32 < 64`), below one stick. Q/K/V/O are
  zero-padded to 128 with the SDPA scale held at `1/sqrt(64)`.
- **Conv2d patch embed runs on the tower's device** (same native Conv2d path as
  SigLIP, using the live `patch_conv` and `ln_pre`). The convolution output is
  cropped in channel-last order and made contiguous before flattening, which keeps
  the row-major patch order. Image-size metadata and the position-id meshgrid
  stay on CPU. The Mistral3 *embedding* adapter (`hf_mistral3_embed.py`) pins
  `vision_tower.patch_conv` and `vision_tower.ln_pre` to CPU, so its patch
  embedding still runs there.

**Combined two-tower adapter — Mistral3** (`hf_mistral3_vision_mm.py`): runs the
Spyre Pixtral tower, applies the stock `multi_modal_projector` (RMSNorm +
`Mistral3PatchMerger` + two linear layers) on CPU, then scatters the image
features into the text-embedding stream once before decoder layer 0. Mistral3
uses a simpler **flat single-injection** pattern (contrast with Granite's
deepstack multi-layer injection):

1. Run Pixtral tower with `output_hidden_states=True`.
2. Select `vision_feature_layer` hidden state(s), apply `multi_modal_projector`
   on CPU → `image_features [N_img_tokens, text_hidden]`.
3. Zero the `[IMG]` token slots in text embeddings (`* keep` elementwise mul);
   scatter `image_features` into those slots with native `masked_scatter` on
   Spyre (`[B, L, 1]` mask, `[N_img_tokens, hidden]` source; torch-spyre #3308).
4. Run the full Mistral text decoder once with the resulting `inputs_embeds`.
   Decode steps are pure text — no image re-encoding.

Multimodal-specific Spyre adaptations (beyond those shared with Granite VLM):

- **`_spyre_text_blocks` vs `_spyre_compiled_blocks`** — `prepare_for_spyre`
  explicitly stores Mistral decoder blocks in `model._spyre_text_blocks` to avoid
  collision with the vision tower's compiled blocks stored by
  `hf_pixtral_vision.prepare_for_spyre` in `model._spyre_compiled_blocks`.
- **`multi_modal_projector` pinned to CPU** after the Spyre device move
  (same pattern as Granite's `layerwise_projectors` pin).
- **`Mistral3PatchMerger`** (`nn.functional.unfold` + `merging_layer`) runs on
  CPU inside the projector — `unfold` doesn't lower on Spyre.

**Gemma 4 VLM** (`hf_gemma4_mm.py`) supports two vision architectures behind one
multimodal frontend. `Gemma4UnifiedConfig` is encoder-free: it projects
processor-merged raw pixel patches directly into the LM embedding space. The
`Gemma4Config` checkpoints have a full Gemma 4 vision transformer. Its dense
transformer blocks run on Spyre; integer position lookup, spatial pooling, and the
text-space projector stay on CPU before features enter the shared Spyre
image-scatter and decoder path. Text preparation dispatches by the nested config:
dense and PLE/KV-sharing checkpoints reuse `hf_gemma4`, while
`enable_moe_block=True` reuses `hf_gemma4_moe`. Gemma4-specific Spyre adaptations:

- **Encoder-free vision embedder compiled on Spyre.** For `gemma4_unified`, the
  attention-free projection core (`LN₁ → Dense → LN₂ → +pos_embs → pos_norm →
  RMSNorm → Linear`) is `torch.compile`d and runs on Spyre. Only the integer-XY
  positional gather and padding strip run on CPU.
- **Full vision transformer blocks on Spyre** (`hf_gemma4_vision.py`). The CPU
  patch projection and learned XY-position lookup produce a fixed 2520-patch
  sequence; it is right-padded to 2560 so the attention score matmul has no ragged
  final stick. Added and processor-padding key columns are masked once, the
  sandwich-RMSNorm/GELU-gated encoder blocks run on Spyre, and the output is
  cropped back to 2520 before the stock CPU spatial pooler. The text-space
  `embed_vision` projector remains on CPU.
- **Two-axis RoPE and head padding.** E2B's 64-wide and 26B-A4B's 72-wide heads
  are padded to 128. Q/K channels and learned norm weights are rearranged so a
  single matrix-form RoPE applies the stock independent X/Y rotations without
  head-dimension slicing. Padded Q/K/V RMSNorm compensates for the added zero
  lanes, preserving the native-width denominator; attention keeps stock's
  explicit scale of 1.0. E2B's finite linear clipping bounds are preserved.
- **Full-tower MLP padding.** The 26B-A4B vision tower's private intermediate
  width is padded 4304→4352 by zero-extending gate/up outputs and down-projection
  inputs. E2B's 3072-wide MLP is already stick-aligned. The 26B-only fp32 output
  standardization remains on CPU with the pooler.
- **Native image-feature scatter** (`_embed_and_scatter`). Image features replace
  whole image-token rows via `masked_scatter` on Spyre with a `[B, L, 1]` mask and
  a `[N_img_tokens, hidden]` source; no full-size CPU additive tensor is built.
  The token/feature count is checked on a compact CPU copy of the mask, and the
  scatter is skipped when a request has no image tokens (the native gather cannot
  take a zero-row source). torch-spyre still computes the mask's prefix count via
  `torch.ops.spyre.cumsum_cpu_fallback`.
- **PLE preserves stock multimodal semantics.** The token-identity component uses
  image-placeholder IDs replaced with the pad token, while the contextual component
  projects embeddings with multimodal positions replaced by the raw, unscaled pad
  embedding weight.
  Decode passes each generated
  token ID through the generic VLM hook so PLE can be recomputed per step. Existing
  producer-cache mapping handles the trailing KV-sharing layers.
- **MoE text composition.** `enable_moe_block=True` selects the existing persistent
  prefill and gathered-decode MoE blocks. Checkpoints combining MoE with PLE or KV
  sharing remain explicitly unsupported.
- **Vision LayerNorms un-fused + fp32 reduction** (`patch_layernorm`). The three
  vision `nn.LayerNorm`s NaN on Spyre's fused lowering on near-constant (small but
  nonzero variance) rows — in **both** bf16 and fp16, so it's a genuine lowering
  defect, not a range issue. The fix is a device-conditional un-fused rewrite with
  the mean/variance reduction promoted to fp32 (the same fp32-reduction doctrine stock
  HF RMSNorm uses), keeping the affine multiply in bf16. Without it the VLM logits are
  all-NaN (see docs/gemma4_mm_vision_layernorm_spyre.md).
- **Bidirectional vision attention at prefill.** `use_bidirectional_attention ==
  "vision"`: full-vision `Gemma4Config` checkpoints keep full-attention layers
  causal and use `AND(sliding_window, OR(causal, blockwise))` for sliding layers.
  Encoder-free `Gemma4UnifiedConfig` checkpoints use `OR(causal, blockwise)` for
  full layers and `OR(AND(sliding_window, causal), blockwise)` for sliding layers,
  matching the stock Unified forward path. Decode steps are pure text (one new
  causal token), so no blockwise band is needed after prefill.
- **Runs in bf16.** Like the rest of the Gemma family (Gemma 3 / EmbeddingGemma),
  Gemma 4 overflows its residual stream in fp16 (`inf` → NaN end-to-end), so it
  runs in bf16. This is a separate concern from the vision LayerNorm defect above,
  which is a device lowering bug fixed device-conditionally in either dtype — not
  the reason bf16 was chosen. Audio and video inputs are asserted out loudly.

## Adding a New Model

See [ONBOARDING.md](ONBOARDING.md) for the full step-by-step guide,
constraint checklist, and a worked example (Granite 3.3 2B with
head_dim padding).

For a side-by-side comparison with the FMS `eager_spyre` approach,
see [docs/fms_comparison.md](docs/fms_comparison.md).

## Known Issues

### Spyre Limitations

| Limitation | Impact | Workaround |
|-----------|--------|------------|
| No `sin`/`cos` ops | RoPE must be precomputed | `PrecomputedRotaryEmbedding` |
| No dtype conversion | RMSNorm must stay fp16 | Patched forward with device check |
| No `aten.slice` in compiled graphs | KV cache indexing would fall back to CPU | Indirect scatter `index_copy_(2, cache_index, k)` — one binary for any write position |
| `head_dim/2 < 64` (sub-stick) | Stickify assertion: `Could not find a host dimension matching stick expr d4 in [...]`. Rule: RoPE matmul requires `head_dim >= 128` (`D/2 >= 64`). | `pad_attention_heads()` pads Q/K/V/O and RoPE freqs to stick-aligned size (e.g. Granite 3.3 2B: 64→128) |
| `partial_rotary_factor < 1.0` | Non-zero offset assertion in stickify | Identity-padded rotation matrices in `PartialPrecomputedRotaryEmbedding` (implemented in `hf_phi3.py`) |
| Zero-length tensors crash `copy_host_to_device` | Segfault on `.to("spyre")` | Create empty tensors directly on device |
| fp16 overflow on CPU for large multipliers | NaN logits on CPU | Test in float32; runs fine on Spyre |
| Stick-misaligned matmul K dim | DDL conversion aborts (`could not identify K symbol` → `dxp_standalone` SIGABRT) — hits SigLIP's `intermediate_size=4304` | Zero-pad the private dim to a stick boundary (`_pad_vision_mlp`); bit-exact |
| `masked_fill_` / `bool.sum()` / boolean indexing don't lower | Image-slot zeroing + deepstack injection crash | Zero via `* keep` mul; Granite's deepstack injection still builds its additive tensor on CPU. Image-feature injection (Gemma4, Mistral3) uses native `masked_scatter` with a `[B, L, 1]` mask (torch-spyre #3308/#3657); its boolean prefix count still emits `torch.ops.spyre.cumsum_cpu_fallback` |
| Depthwise `nn.Conv1d` (groups = channels) gives wrong results; its Conv2d-view rewrite and a shifted-sum rewrite in `[B, C, T]` layout don't lower | Conformer convolution module (Parakeet) | Run it on CPU between two compiled graphs per layer (`hf_parakeet`); costs one 256 KB host↔device round trip per layer |
| `F.glu` gives wrong results | Conformer convolution module | Write it out as `a * sigmoid(b)` |
| `LayerNorm` loses accuracy on large-magnitude inputs | Parakeet residual stream after the ×32 input scale | Pre-scale the input by 1/256 and eps by 1/256²; LayerNorm is scale-invariant, so the output is unchanged |
| Relative-position `_rel_shift` (pad + view) has no lowering; a matmul on a permuted view fails to lower | Transformer-XL-style relative attention (Parakeet) | One-hot einsum table for the shift; `.contiguous()` keys and relative positions padded to a stick multiple |
| `t.float().cpu()` on a 16-bit Spyre tensor returns corrupt data | Spyre → host copies | Copy first, then convert: `t.cpu().float()` |

### Performance Issues

These affect speed but not correctness:

**Compilation overhead (first run):** The first invocation compiles a
graph per layer for each distinct input shape (prefill and single-token
decode). This takes several minutes. Subsequent runs with the same
shapes reuse cached compiled graphs.

The KV write is an indirect scatter (`kv_cache_update` →
`index_copy_(2, cache_index, k)`), where `cache_index` is a *tensor* of
destination positions. One compiled binary serves every write position,
so there is no per-position graph specialization: the write position
never enters a dynamo guard, and generation does not accumulate compiled
binaries against `accumulated_recompile_limit` as it advances.

### Open Work

1. **Multi-iteration benchmarking** — run 5+ iterations to measure
   steady-state latency (after compilation cache is warm)

Decode-path numerical accuracy is no longer open work. Single-token decode was
historically the primary blocker for end-to-end correct generation on Spyre, but
it has been verified working on Granite and Qwen3 (and Gemma 4 E2B/E4B) against
the current torch-spyre `main`: greedy top-1 matches CPU across prefill and four
decode steps. Token-level comparison stays in the gating suite as a regression
guard, not because decode is expected to diverge.
