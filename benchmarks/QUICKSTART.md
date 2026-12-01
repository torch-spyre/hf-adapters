# spyre-bench quickstart

This directory is a **catalog**: YAML files that name the benchmarks we run, so each one has a stable
name and a stable history. The `spyre-bench` CLI reads them; `make` targets wrap the CLI.

Nothing here runs on its own. You pick what to run.

For the full design and the CI/ingest details, see [README.md](README.md).

## Install

```bash
uv pip install 'spyre-bench[ingest] @ git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/spyre-bench'
spyre-bench --help
```

Run every `make` command below from the repo root.

## Try it

No device needed:

```bash
make bench-validate   # is the YAML valid?
make bench-list       # every case, with its stored id
make bench-explain CASE=qwen3-0.6b/config=one-block/mode=prefill-only
```

Needs a Spyre device:

```bash
make bench-smoke                                     # one small case, to check the setup
make bench-run BENCH_SELECTION=hf-models-weekly      # a named set of cases
make bench-run BENCH_CASES=qwen3-0.6b/config=one-block/mode=generate   # comma-separated cases
make bench-quality                                   # GSM8K + MMLU accuracy
```

Output goes to `results/bench/`; the summary of a run is `results/bench/run.json`.

Common knobs: `BENCH_OUT=<dir>` (where results go), `BENCH_ENVIRONMENT=spyre-1card` (how many cards),
`BENCH_TIER=sanity|core|extended`, `BENCH_DIR=<dir>` (a different catalog).

## What the YAML files are

Four kinds of object, spread over the files:

| Kind | Where | Means |
|---|---|---|
| `Project`, `Suite` | `project.yaml` | who owns the catalog, and the two groups of benchmarks |
| `System` | `systems.yaml` | what is under test (backend, precision) |
| `Benchmark` | `hf-models/`, `model-correctness/` | one thing to measure |
| `Selection` | `selections.yaml`, `project.yaml` | a named list of cases to run together |

One `Benchmark` can expand into several **cases** through its `matrix`, which is why
`qwen3-0.6b` becomes `qwen3-0.6b/config=one-block/mode=generate` and five siblings.

## Add a model to the perf benchmarks

`hf-models/` and `selections.yaml` are **generated** — do not hand-edit them.

1. Add the model to `tests/model_lists/perf.yaml`:
   - weekly: mark the registry entry in `tests/model_registry.py` as `weekly_perf`, then
     `python -m tests.generate_perf_yaml`
   - nightly: edit the `nightly.models` list in `perf.yaml` directly
2. `make bench-generate` — writes the new `hf-models/<model>.yaml` and updates the selections
3. `python benchmarks/tools/check_identity_ids.py --update` — adds the new rows to
   `ingest-ids.golden.tsv`; read the diff, it should only add
4. `make bench-validate && make bench-check-ids`

Optional, in `tests/model_lists/perf_bench.yaml`: `est_hours` for a cost hint, and
`benchmark_names` if the benchmark should not be named after the last segment of the model path.

## Add a benchmark of your own

For anything that is not a per-model perf case, write one file by hand. Copy
`model-correctness/eval-gsm8k-qwen3-0.6b.yaml` and edit it. The shape:

```yaml
apiVersion: bench/v1alpha1
kind: Benchmark
metadata: {name: my-benchmark, description: "what it measures"}
spec:
  type: quality                  # perf | quality
  level: service                 # layer (inside a model) | service (whole model)
  tier: extended                 # sanity | core | extended
  system: {type: llm/hf-transformers, backend: spyre}   # or a name from systems.yaml
  est_hours: 0.5                 # required; rough is fine
  workload: {...}                # what to run
  metrics:
    required: [llm.eval.exact_match]
    headline: [llm.eval.exact_match]
  run:
    command: [make, bench-my-case, "CASE={case}", "BENCH_RAW_DIR={raw_dir}"]
  identity:                      # what the stored history is keyed on
    mode: ingest
    profile: generic
    name: my_benchmark
    discriminators: [{key: record_type, value: quality}]
```

Five rules:

- **One name, one file.** The file name matches `metadata.name`, kebab-case, unique in the catalog.
- **`run.command` calls a `make` target**, never a script path. Add the target to
  [mk/bench.mk](../mk/bench.mk) — that way a script's location is written down once.
- **`identity` is the series key.** Changing it later starts a new history, so get it right first,
  then `python benchmarks/tools/check_identity_ids.py --update` to record the ids.
- **No `schedule` key.** How often something runs is the caller's decision, not the file's.
- **Put it in a Selection** if it should run as part of a set. Add a hand-written `Selection` (see
  `project.yaml`); don't edit the generated `selections.yaml`.

Then check it:

```bash
make bench-validate
make bench-check-ids
pytest benchmarks/tests
make bench-run BENCH_CASES=my-benchmark
```

## Start a catalog in another repo

Minimum is one directory with:

- a `project.yaml` declaring a `Project` and at least one `Suite`
- a `systems.yaml` declaring what is under test
- one `Benchmark` file

Point the CLI at it with `BENCH_DIR=<dir>`, or `spyre-bench validate <dir>`.

Models, datasets and card-count environments that several products share ship **with the engine**
(`spyre-bench catalogs --path llm`). Refer to them by name; redeclaring them forks the series label.

## When something fails

| Message | Fix |
|---|---|
| `'spyre-bench' with a '<verb>' verb is not available` | install or upgrade the engine (command above) |
| `no shared catalog, so every Environment reference would dangle` | the installed engine is too old; reinstall, or pass `BENCH_CENTRAL=<dir>` |
| `benchmarks/ is stale` | `make bench-generate` |
| an id moved in `ingest-ids.golden.tsv` | you changed an `identity` block. If that was intended, `--update` the golden table; if not, revert |

`BENCH_OPTIONAL=1` turns a missing engine into a notice instead of a failure, for callers that treat
benchmarks as optional.
