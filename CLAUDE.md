# CLAUDE.md

## Project

HF Adapters for Spyre — runtime monkey-patches that make stock HuggingFace Transformers models run on IBM Spyre accelerators. No forks, no custom model classes.

## Coding Style

- Avoid `typing.cast()` (including imported `cast()`) in generated or modified Python code. Prefer accurate type annotations and type narrowing; fix type mismatches at their source instead of silencing the type checker.

## Build & Test

```bash
# Install (editable)
pip install -e .

# Module config tests (on pod — uses OOT framework, requires torch_spyre + oot_framework)
# First time: uv sync --group oot
bash tests/run_oot_module_configs.sh tests/configs/module_tests/granite_3_3_8b_instruct_spyre.yaml -v
bash tests/run_oot_module_configs.sh tests/configs/module_tests/  # run all configs

# Spyre tests (on pod only — requires torch_spyre)
python3 tests/test_e2e_smoke_spyre.py qwen3
python3 tests/test_e2e_token_compare_spyre.py qwen3
# Spyre tests (on pod only — requires torch_spyre). Pytest-parametrized off the
# model registry; HF paths are test IDs. Use -k <path-substring> or --model-path.
pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py -k "Qwen3-0.6B"                        # by path substring
pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py --model-path Qwen/Qwen3-0.6B           # exact HF path
pytest -s -vvv tests/spyre/test_e2e_smoke_spyre.py --model-path ibm-granite/granite-3.3-8b-instruct  # not in default collection
pytest -s -vvv tests/spyre/test_e2e_token_compare_spyre.py --model-path Qwen/Qwen3-0.6B
pytest -s -vvv tests/spyre/test_e2e_embed_compare_spyre.py --model-path BAAI/bge-base-en-v1.5  # Text embedder
pytest -s -vvv tests/spyre/test_vlm_e2e_spyre.py --model-path ibm-granite/granite-vision-4.1-4b   # multimodal VLM
pytest -s -vvv tests/spyre/test_load_spyre.py    # Spyre load test
```

## Spyre Pod

- Namespace: `a5-deepview`
- Connect: `kubectl exec -it -n $NS $POD -- bash -l`
- Run command: `kubectl exec -n $NS $POD -- bash -lc "<cmd>"`
- Copy project: `kubectl cp . $NS/$POD:$HOME/hf_adapters`
- PYTHONPATH must include the hf_adapters project root (not pip-installed on pod)

## Writing a New Adapter

Every adapter follows the same pattern (see `hf_granite.py` as the canonical example):

1. `_make_compiled_block(layer)` — closure over layer weights, returns `torch.compile(block_forward, dynamic=False)`
2. `_run_forward(model, ...)` — embedding → RoPE → N compiled blocks → final norm → lm_head
3. `prepare_for_spyre(model)` — creates PrecomputedRotaryEmbedding, pads LM head, compiles blocks, compiles the final norm (`model._spyre_compiled_norm`). RMSNorm is usually left as stock HF (PR #2927 lowers the fp32-upcast pattern inside compiled regions). Gemma 2/3 use stock RMSNorm, including their eager final norm; Gemma 4 keeps `_patch_gemma4_rmsnorm`.
4. `load_model(model_path, dtype)` / `generate(model, tokenizer, prompts, **kwargs)` — thin wrappers

Import shared utilities from `hf_common.py`: `PrecomputedRotaryEmbedding`, `apply_rope_matmul`, `kv_cache_update`, `pad_lm_head`, `pad_attention_heads`, `load_model_common`, `generate`.

### CPU Offloading

Use the [generate-cpu-offloading skill](.agents/skills/generate-cpu-offloading/SKILL.md)
to audit an adapter and generate or refresh its declaration.

Add this top-level comment block after any license header and before the module
docstring or any Python code in every adapter file:

```python
# CPU Offloading:
# - torch.linalg.solve
# - rope.rotation_lookup
# End CPU Offloading
```

Use one dotted operator name or qualified operation name per line, without duplicates.
Use a single `# - None` for a reviewed adapter with no offloads, or `# - Unknown`
if the adapter's status cannot be determined. A blank or missing section is invalid.
New adapters use the `hf_*.py` naming convention in `hf_adapters/`; if adding an
exception, update adapter discovery in `utils/generate_cpu_offloading_wiki.py`.

Review the block whenever you change an adapter, and review all affected adapters
when you change a shared or inherited patch. Add newly offloaded operations and
remove operations no longer offloaded on any supported path for that adapter.
Include model computation intentionally placed on the host (including optional
paths and runtime RoPE lookup); exclude initialization, host bookkeeping such as
tracking cache indices, generic downstream postprocessing or generation policy,
and fallbacks internal to the Spyre backend. `None` is not a claim that no CPU
work occurs at runtime.

Run `python -m utils.generate_cpu_offloading_wiki --check` to validate the
declarations. CI runs the same check through `make adapter-coverage-tests`.
Omit `--check` to preview the wiki page by adapter, or use `--by-operation` to
preview the companion page sorted by adapter count.
The wiki workflow publishes on pushes to `main` and manual wiki runs on `main`
in `torch-spyre/hf-adapters`. PRs targeting `main`, tag pushes, other manual wiki
runs, and manual integration runs generate a preview instead. Merge-queue
checks preview only when `GHA_FULL_MERGE_QUEUE_TESTS=true`. The daily test
workflow does not run adapter coverage or generate the wiki page.

### Definition of Done (per adapter)

- [ ] Adapter file in `hf_adapters/`
- [ ] CPU Offloading declaration reviewed and up to date
- [ ] Registry entry in `tests/model_registry.py`
- [ ] Compiles + runs end-to-end on Spyre (`tests/spyre/test_e2e_*_spyre.py`, no crash/NaN)
- [ ] Added to the Verified Checkpoints + Model Family Coverage tables in `ARCHITECTURE.md` (the single source of truth; bump the README badge counts)

## Critical Rules

### head_dim and stick alignment
`head_dim / 2` must be >= 64 (one Spyre stick) for the RoPE matmul to compile. Models with smaller head_dim can use `pad_attention_heads()` to zero-pad Q/K/V/O projections and RoPE frequencies to a stick-aligned size (e.g. Granite 3.3 2B: 64→128). Always check before Spyre testing:
```python
config = AutoConfig.from_pretrained("org/model")
head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
if head_dim // 2 < 64:
    # Use pad_attention_heads() — see hf_granite.py for example
```

### Test ordering matters
Run HF reference forward BEFORE calling `prepare_for_spyre()`. The RMSNorm patch modifies the class globally.

### Zero-length tensors crash Spyre
Create empty KV caches with `device=` parameter, never `.to("spyre")` on a zero-length tensor.

### Gated models
Llama models require HF authentication. HF token is configured on the Spyre pod.

## Current Work

Epic issue #4 tracks adapters for 73 dense full-attention models <10B. Priority:
1. Llama (model_type=llama, covers 16+ models including Yi, CodeLlama)
2. Qwen2 (model_type=qwen2, like Qwen3 but without Q/K RMSNorm)
3. Mistral (model_type=mistral, trivial given Llama)
4. Phi-4 unblock (partial_rotary_factor=0.75 needs compiler fix — head_dim=128 is fine)
5. InternLM2/3, OLMo/OLMo2
6. Non-RoPE: BLOOM, MPT, OPT, GPT-2
