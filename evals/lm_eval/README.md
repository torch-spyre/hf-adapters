# Periodic LM evaluation

`run_benchmarks.py` runs the same YAML/JSON suite with an lm-eval harness model wrapper - either `SpyreHFLM`, which uses HF adapters, or `HFLM` for native Transformers.
The native path does not import `hf_adapters` or require torch-spyre.

## Suite definition

Edit [benchmarks.yaml](benchmarks.yaml) to change the workload.
Each entry can have literal lm-eval task/group IDs, sample limit, few-shot count, context length, generation budget, dtype, batch size, prompting settings, seed, and timeout.
Entry values override `defaults`.
The YAML/JSON config is the single source of benchmark defaults; the runner has
no fallback values. Every setting listed in the shipped `defaults` must be
provided either there or in each benchmark entry. Missing or unknown settings
fail validation before model loading. Set `generation: null` to leave generation
settings to the task; an explicit generation mapping requires `max_gen_toks` and
`do_sample: false`. Generation mappings are replaced as a whole, not deep-merged.
A generation budget must be smaller than `max_length`; HFLM may truncate long prompts to fit the remaining context.

The suite uses 50 questions per task, except IFEval, which uses 32:

| Benchmark | Questions | Generation cap |
|---|---:|---:|
| GSM8K | 50 | 1,024 |
| MMLU: five explicitly listed subjects | 50 per subject (250 total) | scoring only |
| GPQA Diamond zero-shot | 50 | scoring only |
| IFEval | 32 | 1,280 |

`limit` selects up to N documents uniformly without replacement **per leaf task**, including when a group ID is used. A private RNG derived from `seed` and the leaf task ID selects the same subset across models, backends, and runs, independently of task order. Smaller datasets are evaluated in full. The selected indices are passed to lm-eval's `samples` API and evaluated in dataset order; the harness's prefix-only `limit` is not used.

All four harness RNG seeds and IFEval's language detector also use `seed`.
The shipped suite uses greedy, zero-shot generation with chat templates enabled.
Change the YAML to adjust prompting or task counts, and
regenerate affected references.
Task definitions, stop strings, and scoring/extraction rules come from the
pinned lm-eval version unless the suite explicitly overrides them.

GPQA zero-shot answer-choice ordering is a runner-local exception: lm-eval
0.4.13 shuffles with global RNG state that is not captured in the dataset cache
key. Both backends instead use a private per-document RNG derived from SHA-256
of the suite seed, original question/answers, and preprocessing version. The
seed and version are included in the dataset cache key and result protocol;
answer cleaning, prompts, and scoring remain unchanged.

For `ibm-granite/granite-3.3-8b-instruct`, the GPU and Spyre workers render
the default system message with **December 10, 2026**, the date used by the
checked-in GPU references. The override is local to the evaluation tokenizer;
it does not change the machine clock, user messages, or other models. The
worker records the date in `results.json` and still hashes the actual rendered
prompts. Older scores produced with a different date require a new run.

With `dtype: auto`, Spyre uses the normal HF adapters dtype resolutions
(bf16/fp16); Note that native transformers may use a different dtype
(e.g., fp32 where Spyre uses fp16), depending on the target checkpoint.

Install dependencies in an environment with the appropriate torch build:

```bash
python -m pip install -r evals/lm_eval/requirements.txt
python -m evals.lm_eval.run_benchmarks --dry-run
```

Authenticate with `hf auth login` or `HF_TOKEN`. GPQA requires access to
`Idavidrein/gpqa`; gated model repositories need their own access grants.
Datasets are downloaded on first use. For IFEval, Spyre CI reads English Punkt
tables from the [shared cache](../../.github/cache_config/README.md#english-tokenizer-for-ifeval)
and checks sentence tokenization before loading the model. To prepare the same
tables locally, set `NLTK_DATA` to a writable directory in your environment and
run `python3 .github/cache_config/cache_ifeval_punkt.py`.

## One-time GPU references

Use an environment with CUDA-enabled torch and enough GPU memory for the
selected model. Do not use the repository's Spyre/CPU torch lockfile to create
the GPU environment. The GPU requirements include `kernels` for the native FP8
Ministral 3 checkpoints. Use an FP8-capable GPU (e.g. H100) for those models
and allow access to `kernels-community/finegrained-fp8` on first use.

```bash
python -m pip install -r evals/lm_eval/requirements-gpu.txt
python -m evals.lm_eval.run_benchmarks \
  --backend hf --device cuda --write-references \
  --output-dir evals/lm_eval/runs/gpu-reference
```

This reads `weekly.models` from [models.yaml](models.yaml), independently of the
performance suite. The quality roster emphasizes instruction-following and reasoning
checkpoints, with Granite 3.3, 4.0, 4.1 and 4.2 for cross-version comparisons.
Most checkpoints have at least 8B total parameters. The smaller selections cover
Granite 4.0 Micro, OLMoE's sparse expert routing (7B total, 1B active), and
LFM2.5-2.6B's mix of convolution and attention. The larger 8B and 24B LFM2.5
checkpoints use `lfm2_moe`, which the dense LFM2 adapter does not support.
Granite 4.2-30B passed a single-card BF16 Spyre smoke test:
prefill produced finite scores and greedy generation agreed on the first token.
This checks execution, not benchmark accuracy. The local runner processes models
sequentially. To run one model, add `--model ibm-granite/granite-4.1-8b`;
repeat `--model` to select several. `--device cuda:1` selects another GPU.
For a reproducible reference, pass `--model MODEL --model-revision FULL_COMMIT_SHA`.
This pins the tokenizer, configuration and weights for every benchmark. When
comparing, the runner defaults to the checkpoint recorded in the selected GPU
references, so parallel jobs do not follow a moving Hub branch. When no reference
pin is available, the first successful worker resolves the Hub snapshot before
loading; subsequent benchmarks for that model reuse its SHA. Local model
directories can be evaluated but cannot produce a verified Hub reference.

The [committed GPU references](references/README.md) use Transformers 5.26.0.
The 50-prompt IFEval references need a GPU rerun before they can be compared
with the 32-prompt suite. Llama uses the ungated
`unsloth/Meta-Llama-3.1-8B-Instruct` mirror and GPU scores measured on its
own pinned snapshot. The evaluator reports percentage
changes only when the checkpoint, scoring packages, and rest of the recorded
protocol match.

Compact reference files are written to `evals/lm_eval/references/`, one per
model, with successful benchmarks only. Commit those JSON files to make them
available to scheduled CI. Large run artifacts stay in the ignored `runs/`
directory. Existing reference files are protected; use `--overwrite-references`
when deliberately replacing one. A partial rerun replaces that model's reference
file with the successful benchmarks from that run; it does not merge old data.
`--reference-dir` can select a different reference directory.

## Spyre runs and CI

Install the eval requirements in the Spyre runtime and [install spyre-bench](../../benchmarks/QUICKSTART.md).
The Makefile and CI launch catalogued quality cases through spyre-bench. The tests
and scoring code live here in hf-adapters. For example:

```bash
make bench-plan BENCH_SELECTION=model-correctness
make tests TEST_TYPE=quality MODEL_PATH=Qwen/Qwen3-8B QUALITY_ARGS=--dry-run
make tests TEST_TYPE=quality MODEL_PATH=Qwen/Qwen3-8B RESULTS_DIR=results
```

The last command writes the engine run to `results/quality/`. Each case has
its own `raw/benchmarks.json` and its evaluator report and logs under
`repeat-001/lm-eval/attachments/`. Without `MODEL_PATH`, all catalog models
run. `make tests` includes quality in regression and trunk; an execution
failure fails the aggregate command.

The [bench-on-demand workflow](../../.github/workflows/bench-on-demand.yml) runs
the full quality roster alongside the **weekly perf dispatch** (`hf-models-weekly`,
`purpose: weekly`). Jenkins controls the timing; there is no separate quality cron.
For quality alone, dispatch `model-correctness` and optionally specify models.

For PR debugging, [test_pull_request](../../.github/workflows/test_pull_request.yaml)
keeps quality in the normal regression. To run only quality for one model on this branch:

```bash
gh workflow run test_pull_request.yaml --ref lm_eval -f test_type=quality -f quality_models=Qwen/Qwen3-8B
```

Both CI entry points call the [same spyre-bench worker](../../.github/workflows/_lm-eval.yaml).
Each model/benchmark pair gets one single-card job on the selected source SHA and
image. The default roster is 20 models × four benchmarks. Up to 20 jobs run at
once; set `LM_EVAL_MAX_PARALLEL` to adjust that limit. A failed case fails the PR
check and preserves its available logs; other cases continue.

Every benchmark runs in a fresh process. Errors and timeouts are
recorded, remaining benchmarks continue, and any execution failure makes the
command/job fail. A missing
reference does not fail the job, and quality changes are reported without an
automatic regression threshold.

Each run writes a measurement payload, `benchmarks.json`. Diagnostics live under
`attachments/`: the frozen `suite.json`, compact `report.json`, rendered
`summary.md`, and per-benchmark output. Per-benchmark `results.json` contains
the detailed harness output. CI streams the worker's stdout and stderr from
`run.log` into the Actions console while the case runs. The artifact keeps the
original log, including progress bars. A temporary
`.worker-result.json` transfers each worker's result to the supervisor and is
consumed after the worker exits.
CI attaches the
Markdown summary to the job and retains artifacts for 30 days, including on
failure. Per-sample model outputs, metrics, document IDs, and provenance hashes
are saved in `samples.json` attachments. Dataset documents, input prompts, and
targets are omitted to avoid publishing gated source text.
Output directories must be empty; omitting `--output-dir` creates a dated run.

Each CI evaluation job also derives its tested software artifact ID on that
job's runner, using the shared torch-spyre identity script and library from
`main`. The base image is read from `/home/senuser/spyre_artifact.json`, falling
back to `/home/senuser/spyre_artifact_id.txt`. The installed change is
`hf-adapters@<checked-out-sha12>`. With `prebaked_image=true`, torch-spyre stays
from the image. When regression installs a pinned torch-spyre revision, the
record also includes `torch-spyre@<installed-sha12>` and retains the full SHA
in `attachments/torch-spyre-sha.txt`.

The job summary and capture-step outputs expose `artifact_id` and
`base_artifact_id`. The downloaded `lm-eval-<model-token>-<benchmark-token>` artifact includes
`attachments/artifact-id.txt`, containing the full record:

```text
<artifact_id>|<base_artifact_id>|hf-adapters@<sha12>
```

The attachments also retain `hf-adapters-sha.txt`, `identity-library-sha.txt`,
and any image stamp files available on the runner. Capture is staged outside
the evaluation output and preserved after evaluation, including failures.
Each matrix job retains its own record. An unstamped image produces a warning
and no invented ID; identity capture errors do not prevent evaluation.

## Quality results

The evaluator writes `benchmarks.json` for **kind `benchmarks`, tier `quality`**.
CI publishes the archive under its spyre-bench case name. PR debugging retains
results in Actions. For weekly or on-demand runs with `ingest: true`, the
[bench workflow](../../benchmarks/README.md#quality) passes the archive directly
to the shared ingest action along with the identity of the tested software.

```text
output/
  benchmarks.json
  attachments/
    suite.json
    report.json
    summary.md
    <model-key>/<benchmark-id>/
      results.json
      samples.json
      run.log
```

`benchmarks.json` contains `{"benchmarks": [...]}`. Each entry has:

- `name`: the YAML benchmark ID, such as `gsm8k` or `mmlu`.
- `props`: full model ID, leaf task ID, actual `num_fewshot`, extraction `filter`,
  and a `protocol` fingerprint of the leaf's settings, checkpoint, precision,
  task/scoring versions, preprocessing, and sampled document/prompt/target hashes.
  This keeps different workloads distinct without including the backend, device
  ordinal, runtime versions, or run timestamp in the benchmark identity.
  IFEval also has `sample_unit: prompt` or `sample_unit: instruction`.
  Metrics for the same task/filter/unit with different observation counts get
  `observation_count` to distinguish their identities.
- `backend`: `spyre`, or the native device type (`cuda`, `cpu`, `mps`, etc.).
- `measurements`: raw scores using metric names such as `exact_match` and
  `acc_norm`; the lm-eval filter suffix is represented by `props.filter` instead.
- `iterations`: actual observations behind those scores, not the configured limit.

Entries with the same task, filter, observation unit, and count share a
measurements mapping. Different denominators get separate identities with
disjoint metrics: IFEval prompt scores count prompts, while instruction scores
count instructions, even when both counts happen to be equal. This distinction
is required because the ingestion writer merges equal benchmark identities and
sums their iterations; splitting only the JSON rows would lose the denominators.
Failed benchmarks and group-level aggregates are retained in the diagnostic
report but not exported as leaf-task measurements. Reference scores and percentage
changes remain in the diagnostic report; they are not ingested as quality scores.
The payload is updated after every benchmark, retaining successful results when
another benchmark fails. Files under `attachments/` are diagnostics, not measurements.

## Score confidence intervals

GPU and Spyre runs show approximate 95% confidence intervals beside each
supported score in the console and `attachments/summary.md`. For example,
47 correct answers out of 50 gives `0.94 [95% CI: 0.8378, 0.9794]`.
These intervals describe uncertainty from sampling questions or prompts.
They do not measure run-to-run variation or test the difference between
backends, which evaluate the same examples.

- GSM8K, each MMLU subject, GPQA and IFEval prompt accuracy use Wilson score
  intervals with the actual observation count for each metric and filter.
  These are binomial approximations without a finite-population correction.
- IFEval instruction accuracy uses a percentile bootstrap with 10,000 draws
  seeded from the suite. Each draw resamples whole prompts with replacement,
  then divides the total passed instructions by the total instructions.
  This keeps instructions from one prompt together. If all prompts have the
  same pass rate, the interval is omitted because resampling gives no variation.

`attachments/report.json` and new GPU references store the bounds and method in
`ci95` on each metric row. Compatible comparisons include `reference_ci95`
when available. Older references have enough information to reconstruct Wilson
intervals, but lack the per-prompt instruction outcomes needed for bootstrapping.
Group aggregates and unsupported metrics have no interval. The dashboard
payload continues to contain only the original scores.

## Comparing with a reference

For each task/metric/filter, the report calculates:

```text
percent_change = 100 * (current - reference) / abs(reference)
```

For example, 0.70 versus a reference of 0.80 is **−12.5%**, not −10 percentage
points. The JSON also contains the absolute score delta and metric direction.
A zero baseline has an undefined percentage (`null` / `N/A`) but retains its
absolute delta. Missing metrics or references are explicitly marked.

Comparison requires the same effective suite settings, pinned harness and scoring
library versions, task versions, loaded checkpoint SHA, model dtype, and hashes
of the actual sampled documents, prompts, and targets. The sampling algorithm and
seed are recorded in the protocol; original document indices are recorded alongside
the hashes in `attachments/report.json` and reference files. For IFEval only, the
document fingerprint omits null-valued entries in each instruction's `kwargs`:
Arrow can pad absent arguments with nulls. This keeps existing sparse GPU
references comparable without changing the prompts, targets, or scoring inputs.
Unknown checkpoint SHAs or any mismatch produce `incompatible_reference` with
the differing fields.
References remain reusable when unrelated benchmarks are changed. Torch and
torch-spyre versions are recorded but are not required to match between GPU
and Spyre. Local checkpoints without a Hub commit SHA can run, but cannot be
automatically compared as a verified matching reference.

Reports and references use the same version-1 JSON format:
`models[model][benchmark]` contains the execution status, protocol, and a flat
`metrics` list. Each metric row contains `task`, `metric` (including its filter),
`value`, `higher_is_better`, `iterations`, and `num_fewshot`. When comparable, that same row also contains
`reference`, `delta`, `percent_change`, and `comparison`. Reference files are
reports restricted to one model's successful benchmarks.

## Local checks

```bash
python -m pytest -q evals/lm_eval/test_benchmarks.py
python -m pytest -q evals/lm_eval/test_dashboard.py
python -m pytest -q evals/lm_eval/test_workflow.py
python -m pytest -q evals/lm_eval/test_gpqa.py
python -m unittest evals.lm_eval.test_spyre_lm_eval_backend
```

The suite tests include offline native HFLM scoring and generation with a tiny
local model, reference compatibility, percentage calculations, model selection,
and continuation after failures. The benchmark conformance tests also replay a quality
archive through spyre-bench and check the exported IFEval observation counts.
