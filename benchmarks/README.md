# Benchmark definitions

New here? Start with [QUICKSTART.md](QUICKSTART.md): install, run a benchmark, add one. This file is the
reference — what belongs in the catalog, how the ids are derived, and how CI uses it.

Declarative `bench/v1alpha1` definitions read by the `spyre-bench` engine. They run beside the existing perf path,
never instead of it unless asked: `BENCH_MODE` is `off` by default, the `perf` tier and its Makefile targets behave as
before, and no required check depends on this directory.

## Layout

| Path | Content |
|---|---|
| `project.yaml` | Adopts `model-layer` and `llm-eval`, supplies commands and slot rows, and declares the `model-correctness` Selection |
| `systems.yaml` | `op-library` for perf and one generated System per LM evaluation model |
| `selections.yaml` | `smoke`, `hf-models-nightly`, `hf-models-weekly`, generated |
| the engine's shared catalog | environments, models and checkpoint assets; `spyre-bench catalogs --path llm` |
| `ingest-ids.golden.tsv` | the ids the ingest writes for perf report, kernel and total rows (synthetic fixtures) |
| `tools/`, `tests/` | case runners, the identity conformance check, the collector, and their tests |

The card-count Environments (`spyre-1card`, ...) are **not** declared here: they ship with the engine
(`spyre-bench catalogs --path llm`), which `mk/bench.mk` passes as `--central` so several products share one
spelling of "one card" and one `device.count` series label. A deployment's own `ci-*` Environments and node classes
compose with those through `BENCH_CENTRAL`; the two are added, never substituted, so a leg that supplies its own
central catalog does not strand the shared references.

## Perf: from `perf.yaml`

`tests/model_lists/perf.yaml` stays the single model list. Regenerate after editing it or
`tests/model_lists/perf_bench.yaml`:

```bash
python scripts/generate_bench_definitions.py          # write
python scripts/generate_bench_definitions.py --check  # fail when stale
```

| Source | Definition |
|---|---|
| `nightly.models` | tier `core`; Selection `hf-models-nightly` |
| `weekly.models` | tier `extended`; Selection `hf-models-weekly` |
| `perf_bench.yaml` `sanity_model` | tier `sanity`; Selection `smoke` holds one of its cases |
| model path | benchmark name: last path segment, lower-cased, unless `benchmark_names` maps it |
| `exclude.yaml` | not mapped; `perf-tests` keeps applying it per architecture |

Each model expands to six cases: `config` (`full-model`, `one-block`) by `mode` (`prefill-only`,
`decode-only`, `generate`), the vocabulary the existing model rows already use. The cases use the
`kernel/layer` workload of the `kernel` pack; the neutral runner name is `kernel-bench`.

### Identity

Every Benchmark carries an `identity` block (`mode: ingest`, `profile: perf-kernel`), so the engine's stored
`benchmark_id` is the id the ingest writes for the same row. The name is the model's bare name as the perf suite
reports it in the explicit `model` tag, lower-cased. Granite checkpoints have separate series; the
`granite-4.1-8b` series does not inherit history from the old shared `granite` series. The six discriminators
are the ones the report parser hashes:
`record_type: model`, `config_name` and `run_mode` from the case, and empty `input_shapes`, `kernel_name`,
`is_total` for the model-level row.

`make bench-check-ids` (and the `bench-conformance` workflow) derives each id twice, once from the definitions
through the engine and once by running the ingest's own parsers over a synthetic report (benchmark report row; for the
kernel breakdown a raw-named kernel, two compiled kernels and a Total), and fails when they differ, when an id in the
golden table moves, or when a definition declares a `schedule` or lacks `est_hours`. Changing an id on purpose means
`python benchmarks/tools/check_identity_ids.py --update` and a reviewed golden diff, which starts a new series.

The legacy model rows with `run_mode` `null` (reports written before the mode tag existed) are not declared: no new
rows are expected for them.

Names of models the suite has not reported yet are the bare-name rule applied; the first real report decides
whether the suite spells one differently (a `granite_` op would fold into `granite`), and the definitions then
need a `benchmark_names` entry.

## Cost and cadence

`spec.est_hours` on a Benchmark is the only cost hint (`perf_bench.yaml`, placeholder until measured). When and how
often a Selection runs belongs to whoever invokes it, never to these files.

## Running

`BENCH_MODE` selects how `make tests TEST_TYPE=perf` uses the engine:

| `BENCH_MODE` | Effect |
|---|---|
| `off` (default) | nothing changes |
| `side-by-side` | the legacy `perf-tests` runs as before; then `make bench-perf` runs the engine over the same models, reading the legacy reports (`BENCH_PERF_RESULTS`), into `$(RESULTS_DIR)-bench`. Nothing is measured twice and the legacy results are not touched; an engine failure is reported, never fatal |
| `replace` | only the engine path; each case's run command runs `make perf-tests` (`BENCH_MODE=off`) once per model |

`BENCH_MODE` is read from the environment as well as the command line, as every `BENCH_*` variable is (a CI cell sets
it through its environment). `replace` therefore skips the legacy perf run wherever it is set.

A case's run command is `make bench-model-case`, which is the one place `tools/run_model_case.py`'s path is
written down (`mk/bench.mk`), so moving the runner is a one-line change rather than a regenerate. It keeps the testcases of its own model, config and mode from the
report, writes them to the case's `raw/` directory (the layout the unchanged XML ingest reads) and a `metrics.json`
with the wall-clock time for a native bundle. The engine hands a command only the variables named in
`BENCH_PASS_ENV`; `bench-perf` adds `BENCH_PERF_RESULTS` itself, other variables the suite needs (`HF_TOKEN`, ...)
have to be named for `replace` to work.

Two ways to ingest the engine's output, both next to the legacy ingest:

| Route | How | Notes |
|---|---|---|
| `xml` | `make bench-collect`, then the ingest action with `xml-dir` | same measurement keys and series as the legacy rows; this is what Jenkins hands to its unchanged ingest step |
| `native` | the ingest action with `bench-dir` and `channel-trust: ci` | the engine's Results as a `bench` bundle; `workflow: integration-tests` files them in the legacy GHA series. `ci` only from a job that runs this repository's code with its own secrets, never on `pull_request`, `pull_request_target` or `workflow_run`; a comment-triggered run passes `lab` |

`.github/workflows/bench-on-demand.yml` serves both routes: the Jenkins orchestrator's `bench` cell dispatches it
(so its `workflow_dispatch` inputs must keep the declared names that cell maps -- `ref`, `repository`, `runner_label`,
`prebaked_image`, `run_id`, `test_type`, `purpose`, `selection`, `clickhouse_env`, `triggering_repo`,
`triggering_sha`; GitHub 422s the whole dispatch on one this file omits), and a human can dispatch it by hand. Rows
go to the dev instance unless `clickhouse_env: prod` is set explicitly, and a prod request with no prod login fails
rather than landing in dev. Advisory throughout.
While both paths write rows, a series is counted twice by anything that reads both (the HUD projection, until the
schema owner filters bench rows out).

## Quality

The `model-correctness` Selection launches the same (model, benchmark) pairs as
[LM evaluation](../evals/lm_eval/README.md). `make bench-generate` reads the evaluator's
[model roster](../evals/lm_eval/models.yaml) and [suite](../evals/lm_eval/benchmarks.yaml).
The engine's `llm-eval` bundle crosses the model and task rows in
[`project.yaml`](project.yaml). Each model row selects a [System](systems.yaml) that
names a shared Model and uses the precision from the committed GPU reference.
The evaluator still owns sampling,
prompting, scoring, timeouts, and reference comparisons.

Before adding or repinning a model, make sure the shared catalog has the exact
Hugging Face repository and revision in the GPU reference. The catalog name defaults
to the lower-case model basename; use `catalog_names` in the roster for exceptions.
Run `make bench-generate` and `pytest benchmarks/tests/test_conformance.py -k quality`
to verify that the planned weights match the evaluator's command.

```bash
make bench-plan BENCH_SELECTION=model-correctness   # list the launch cases, no inference
make bench-quality                                 # run them all, sequentially, on this machine
make bench-run BENCH_TYPE=quality BENCH_CASES=lm-eval-qwen--qwen3-8b-5a08821ba6-ifeval
```

Install the [eval requirements](../evals/lm_eval/requirements.txt) in the Spyre runtime.
If the harness is installed in a separate environment from the engine, set
`BENCH_EVAL_PYTHON=/path/to/runtime/bin/python`. Pass `BENCH_PASS_ENV=HF_TOKEN,NLTK_DATA`
when using gated datasets or the shared IFEval tokenizer cache.

Each case launches `python -m evals.lm_eval.run_benchmarks` and keeps its archive in
`cases/<case-dir>/repeat-001/lm-eval/`. Read scores from the archive's **benchmarks.json**;
`attachments/` contains the report, reference comparisons, and logs.
Spyre-bench copies the payload unchanged to `cases/<case-dir>/raw/benchmarks.json`
and displays scores by leaf task/filter/metric in the repeat sidecar. The engine's launch
ID identifies the configured job; the evaluator's rows carry the measured protocol, actual
observation counts, and distinct scoring units. They are the input to generic quality ingest.
To read a downloaded single-job archive without running inference again, select its exact
case with `BENCH_CASES` and pass `BENCH_EVAL_FROM_RUN=/absolute/path/to/archive`.

The scheduled weekly perf dispatch (`selection: hf-models-weekly`, `purpose: weekly`) also runs the full
quality roster. It uses the same Jenkins schedule as perf. Nightly perf and manual perf-only dispatches
are unchanged. To run just quality, dispatch `bench-on-demand` with `selection: model-correctness`.
Both routes call the reusable
[LM evaluation workflow](../.github/workflows/_lm-eval.yaml). Each pair runs once on its own
pod and publishes the usual archive named after the case. With `ingest: true`, the workflow reads
that archive's measurement payload and tested artifact identity; it does not ingest the diagnostic
attachments or run the harness a second time.

## Make targets

`mk/bench.mk` wraps the CLI: `bench-generate`, `bench-check-catalog`, `bench-validate`, `bench-check-ids`,
`bench-list`, `bench-explain CASE=...`, `bench-plan`, `bench-run` (plans first unless `BENCH_PLAN` names a plan),
`bench-collect`, `bench-verdict`, `bench-perf`, `bench-quality`, `bench-smoke`, and the two per-case
seams `bench-model-case` / `bench-eval-case` (invoked by the engine, not by hand). Parameters are `BENCH_*` variables (`BENCH_DIR`, `BENCH_CENTRAL`,
`BENCH_PACK`, `BENCH_SELECTION`, `BENCH_CASES`, `BENCH_TIER`, `BENCH_TYPE`, `BENCH_PURPOSE`, `BENCH_ENVIRONMENT`,
`BENCH_SUBJECT_ID`, `BENCH_RUN_ID`, `BENCH_RESULTS_DIR` (alias `BENCH_OUT`), `BENCH_MODE`). `bench-list` is the
engine's `ids` verb; there is no `report` verb, so a run's own summary is `BENCH_RESULTS_DIR/run.json`.
When the engine, a verb in the installed version, or the engine's shared catalog is missing, a target prints the
cause and the install command and exits 2; `BENCH_OPTIONAL=1` turns that into a notice and exit 0, and
`BENCH_REQUIRED=1` wins over it. `BENCH_ENVIRONMENT` defaults to `spyre-1card`, from the shared catalog.

## CPU pinning

Pinning is a plan-time request, applied by the engine when it runs the plan; the Makefile contains no `taskset`.

| Variable | Meaning |
|---|---|
| `BENCH_CPU_PINNING` | `none`, `device_local`, `per_device` or `explicit` (empty: the Environment's own request, else none) |
| `BENCH_CPU_SET` | CPU list, only with `explicit` |
| `BENCH_PIN_OPTS` | comma-separated `key=value`: `cores_per_device`, `spread`, `smt`, `layout`, `launcher`, ... |
| `BENCH_REQUIRE_PINNING` | `1`: an unverified or violated placement caps the result at suspect |

```bash
make bench-plan BENCH_CPU_PINNING=per_device BENCH_PIN_OPTS=cores_per_device=4,layout=ranks BENCH_REQUIRE_PINNING=1
make bench-run  BENCH_PLAN=results/bench/plan.json
```

A tensor-parallel case starts its ranks with `torchrun`, one process per rank. With `layout=ranks` the case command must
run the ranks behind the engine's generated `{pin_wrapper}` (`torchrun --no-python ... {pin_wrapper} python script.py`),
which pins each rank by `LOCAL_RANK`; for every other policy the wrapper only passes the command through. Do not use
`BENCH_PREFIX` for pinning: it prefixes the engine process, not the ranks. Pinned and unpinned runs are separate series
through the derived label `env.label.cpu_pinning`; add it to `series_labels` in `project.yaml` to track both.
Thread pools should match the pinned set: record `OMP_NUM_THREADS` and `SPYRE_NUM_CPUS` for the run. Whether pinning
helps a model is measured per node class with the engine's `bench-pinning-matrix`.

The pre-commit hook `bench-validate` always checks that the generated files are current -- that step needs only
PyYAML, and it is the guard that keeps `tests/model_lists/perf.yaml` the single source of truth, so gating it behind
an installed engine would switch it off for everyone without one. Only the engine-dependent steps (validate,
check-ids) pass with a notice when the engine is absent; `BENCH_REQUIRED=1` makes those fail too.
