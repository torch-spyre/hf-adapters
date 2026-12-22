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
make bench-quality                                   # the full LM quality matrix (install eval requirements first)
```

Output goes to `results/bench/`; the summary of a run is `results/bench/run.json`.

For quality, the scores are in each evaluator archive's `benchmarks.json`. See [Quality](README.md#quality) to run one case or read an existing workflow archive.

Common knobs: `BENCH_OUT=<dir>` (where results go), `BENCH_ENVIRONMENT=spyre-1card` (how many cards),
`BENCH_TIER=sanity|core|extended`, `BENCH_DIR=<dir>` (a different catalog).

### Nightly and weekly

A `Selection` is a named set of cases; that is the whole difference between the two runs. Nothing in
the catalog says "nightly" -- a CI schedule decides when, and `BENCH_PURPOSE` records who asked so a
scheduled run can be told from an ad-hoc one.

| Selection | Cases | Used for |
|---|---|---|
| `smoke` | 1 | checking the harness; never ingested |
| `hf-models-nightly` | 18 | **nightly** -- the `nightly.models` section of `perf.yaml` |
| `hf-models-weekly` | 156 | **weekly** -- the `weekly.models` section of `perf.yaml` |
| `model-correctness` | 80 | 20 models × four benchmarks from [evals/lm_eval](../evals/lm_eval/README.md) |

The scheduled weekly perf dispatch also launches the full LM quality roster through spyre-bench.
To run quality on its own, select `model-correctness` in bench-on-demand.

```bash
make bench-plan BENCH_SELECTION=hf-models-nightly BENCH_PURPOSE=nightly   # no device: what would run
make bench-plan BENCH_SELECTION=hf-models-weekly  BENCH_PURPOSE=weekly

make bench-run  BENCH_SELECTION=hf-models-nightly BENCH_PURPOSE=nightly \
                BENCH_SUBJECT_ID=<build uuid> BENCH_INGEST=1              # needs devices
make bench-verdict                                                        # what the store decided
```

Changing the cadence is a change to the CI job. Changing *which models* run is a change to
`tests/model_lists/perf.yaml` followed by `make bench-generate`.

## What the YAML files are

Every file declares one or more objects, each with a `kind`:

| Kind | Where | Means |
|---|---|---|
| `Project`, `Suite` | `project.yaml` | who owns the catalog, and the perf and LM evaluation suites |
| `System` | `systems.yaml` | what is under test (backend, precision) |
| `Benchmark` | the engine's `model-layer` bundle; generated `lm-eval/lm-eval.yaml` | one thing to measure |
| `Selection` | `selections.yaml`, `project.yaml` | a named list of cases to run together |
| `Store`, `Asset`, `Dataset`, `Model` | the engine's shared catalog (`spyre-bench catalogs --path llm`) | where input files live, pinned by sha256 or revision |

One `Benchmark` can expand into several **cases** through its `matrix`, which is why
`qwen3-0.6b` becomes `qwen3-0.6b/config=one-block/mode=generate` and five siblings.

## How this directory was built

Half of it is hand-written and half is generated. Before editing anything, check which:

| File | Written by |
|---|---|
| `project.yaml`, `systems.yaml` | by hand outside the generated blocks; `make bench-generate` updates model rows and LM evaluation systems |
| the `slots:` block of `project.yaml`, `selections.yaml` | `make bench-generate` — markers and header say so; edits are overwritten |
| `lm-eval-models.yaml`, `lm-eval/lm-eval.yaml` | `make bench-generate`, from the LM evaluator configs and references |
| `ingest-ids.golden.tsv` | `python benchmarks/tools/check_identity_ids.py --update` |

The order it was bootstrapped in, which is the same order you would build a new catalog in:

```bash
# 1. hand-write project.yaml (which bundles to adopt, the command, the identity) and systems.yaml
# 2. generate the model rows from the model list we already keep
make bench-generate
# 3. record the id every case will store, so a later edit that moves one fails loudly
python benchmarks/tools/check_identity_ids.py --update
# 4. check
make bench-validate && make bench-check-ids
```

Step 1 is the only step that is judgement. Step 2 exists because the model rows differ only by
a name and a tier — writing them by hand would mean 26 places to edit, so
[scripts/generate_bench_definitions.py](../scripts/generate_bench_definitions.py) derives them from
`tests/model_lists/perf.yaml`, which stays the one model list. `make bench-check-catalog` fails if
the two drift apart.

## Add a model to the perf benchmarks

The perf Benchmark ships with the engine; this repository supplies only the model rows. Those rows
(between the markers in `project.yaml`) and `selections.yaml` are **generated** — do not hand-edit them.

1. Add the model to `tests/model_lists/perf.yaml`:
   - weekly: mark the registry entry in `tests/model_registry.py` as `weekly_perf`, then
     `python -m tests.generate_perf_yaml`
   - nightly: edit the `nightly.models` list in `perf.yaml` directly
2. `make bench-generate` — adds the model's slot row and updates the selections
3. `python benchmarks/tools/check_identity_ids.py --update` — adds the new rows to
   `ingest-ids.golden.tsv`; read the diff, it should only add
4. `make bench-validate && make bench-check-ids`

Optional, in `tests/model_lists/perf_bench.yaml`: `est_hours` for a cost hint, and
`benchmark_names` if the benchmark should not be named after the last segment of the model path.

## Add a benchmark of your own

For anything no bundle covers, write one file by hand in a Suite folder of this catalog. The shape:

```yaml
apiVersion: bench/v1alpha1
kind: Benchmark
metadata: {name: my-benchmark, description: "what it measures"}
spec:
  type: quality                  # perf | quality
  level: service                 # layer (inside a model) | service (whole model)
  tier: extended                 # sanity | core | extended
  system: {type: llm/engine, engine: hf-transformers, backend: spyre}   # or a name from systems.yaml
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

You probably do not need to write a Benchmark at all. The engine ships them as **bundles**
(`spyre-bench suites`), so the minimum that validates is one directory with:

- a `project.yaml` declaring a `Project`, the bundles it `adopts`, and the `run` / `identity` those
  bundles leave to you
- a `systems.yaml` declaring what is under test, under the name the bundle refers to

Point the CLI at it with `BENCH_DIR=<dir>`, or `spyre-bench validate <dir>`. Write a Benchmark file
of your own only for something no bundle covers.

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
