# Transformers 5.26 compatibility checks

The project pins Transformers 5.26.0. The lockfile also resolves its required Hub
2.x and kernels dependencies. Adapter loaders explicitly set `use_kernels=False`:
Transformers now enables Hub kernels by default, and those kernels do not support
the Spyre device. The adapters continue to prepare stock HuggingFace modules.

The migration also updates tensor-parallel hooks to receive `config` and
`mesh_manager`, restores Gemma 4 and Qwen3.5 expert sharding in automatic TP plans,
and updates Gemma 4-family RMSNorm epsilon attributes, Pixtral rotary
embedding access, Muse vision interpolation coordinates, EmbeddingGemma 2 vision
outputs, and the generation output's `cache` field.
The shared Gemma 4 norm patch requires the Transformers 5.26
`variance_epsilon` attribute in both stock and private DSpark norm implementations.

## CPU

Run from the repository root:

```bash
uv sync --frozen --no-default-groups --group dev --group test --group models-ops
uv run --no-sync pre-commit run --all-files
uv lock --check
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 uv run --no-sync python -m pytest \
  tests/cpu tests --ignore=tests/test_modules.py \
  --ignore=tests/test_modules_custom.py \
  --ignore=tests/cpu/test_spyre_direct_load.py \
  --run-slow -vv --tb=short --junitxml=cpu-full.xml
uv run --no-sync python - <<'PY'
import pytest
import torch

torch.utils.rename_privateuse1_backend("spyre")
raise SystemExit(pytest.main(["tests/cpu/test_spyre_direct_load.py", "-q"]))
PY
```

Offline mode requires complete cached checkpoints and tokenizer files. Remove
`HF_HUB_OFFLINE=1` when downloading missing files; gated checkpoints also require
HuggingFace authentication. The full suite includes production checkpoints,
including Qwen3.6 35B and Muse 30B, so allow enough host memory for their weights
and forward intermediates. Spyre tests collected on a CPU machine are skipped.
The two root module-harness files are exercised separately through OOT on the
pod; collecting them in the CPU command also collects device-only tests.
The mocked DMA routing file runs in its own process: naming its Spyre device
requires registering PyTorch's PrivateUse1 alias, which otherwise affects
Dynamo's accelerator detection in unrelated CPU compilation tests.

For a focused migration regression run:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 uv run --no-sync python -m pytest \
  tests/cpu/test_tensor_parallel_loading.py \
  tests/cpu/test_spyre_tensor_parallel.py \
  tests/cpu/test_transformers_tp_contract.py \
  tests/cpu/test_rotary_config_compatibility.py \
  tests/cpu/test_vision_transformers_compatibility.py \
  tests/cpu/test_embeddinggemma2.py \
  tests/cpu/test_gemma4_rmsnorm_compatibility.py \
  tests/cpu/test_xpress_cpu.py \
  tests/cpu/test_muse_glimmer_mm.py \
  tests/test_hf_catalog_retry.py -q --tb=short
```

These checks use real CPU distributed workers and saved small checkpoints,
compare adapter outputs with native HuggingFace outputs, and guard the upstream
tensor-parallel signatures. The rotary loading checks also verify that adapter
loads disable Hub kernels. Native reference forwards run before adapter
preparation, which can patch shared HuggingFace classes.

## Spyre

Use a pod with torch-spyre and the pinned project dependencies, and include the
checkout root in `PYTHONPATH`. Serialize test invocations: even OOT collection
can initialize Spyre and conflict with another process using the cards.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
export OMP_NUM_THREADS=2 SPYRE_NUM_CPUS=2 TORCHINDUCTOR_COMPILE_THREADS=2
SPYRE_DEVICES=0 python -m pytest tests/spyre --run-slow -vv --tb=short \
  --junitxml=spyre-full.xml
```

Run the two-card initialization check in its own fresh process group, followed
by the shared two-card regressions:

```bash
export SPYRE_DEVICES=0,1 COLL_ALLREDUCE_ALGO=PairwisePow2
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --max-restarts=0 -m pytest \
  tests/spyre/test_tp_initialization_spyre.py -q --tb=short
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --max-restarts=0 -m pytest \
  tests/spyre/test_tp_embedding_collective_spyre.py \
  tests/spyre/test_tp_rowwise_bias_spyre.py \
  tests/spyre/test_tp_transformers_loading_spyre.py -q --tb=short
```

Existing strict numerical expected failures for hybrid Qwen3.5 MoE
([#772](https://github.com/torch-spyre/hf-adapters/issues/772)) and Gemma 4 MoE
([#773](https://github.com/torch-spyre/hf-adapters/issues/773)) remain in place.
Loading errors, compilation errors, and non-finite outputs do not qualify for
those expected failures.

## OOT module configurations

Install the `oot` dependency group in the pod environment. With that environment
active, the normal entry point is:

```bash
SPYRE_DEVICES=0 make model-module-tests RESULTS_DIR=results JUNIT_XML=1
```

This target sources `$HOME/.bashrc`. When testing in a separate migration
environment, reactivate that environment after sourcing the image setup and
invoke the same OOT runner directly:

```bash
source "$HOME/.bashrc"
export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD" TORCH_DEVICE_ROOT="$PWD" SPYRE_DEVICES=0
mkdir -p results
task_results="$PWD/results"
task_runner=$(python -c 'import os, oot_framework; print(os.path.join(os.path.dirname(oot_framework.__file__), "run_test.sh"))')
for task_config in tests/configs/module_tests/*.yaml; do
  bash "$task_runner" "$task_config" -p tests.module_capability_plugin \
    -q --tb=short --junit-xml="$task_results/$(basename "$task_config").xml"
done
```

Record actual results, checkpoint exclusions, environment versions, and baseline
comparisons in the migration PR linked to
[#869](https://github.com/torch-spyre/hf-adapters/issues/869). A focused run does
not establish that every production checkpoint, OOT configuration, or four-card
path passes.
