# Weekly inference placement

`push-to-clickhouse.yaml` records `fully_on_spyre` and `cpu_ops` for each model
in the weekly scan. CSV artifacts expose them as columns. The schema-v2 writer
stores them on the **Spyre** capability row in `capability_runs.props`, and
`weekly_report.py` reads them back into the per-model snapshot rows. The existing
`verified_on_spyre` correctness verdict is independent of execution placement.

| `fully_on_spyre` | Meaning |
| --- | --- |
| `True` | Instrumented inference completed, Spyre activity was observed, and no CPU tensor computation or runtime CPU fallback was observed. |
| `False` | CPU computation/fallback was observed, or completed inference had no Spyre activity. |
| Empty / NULL | No inference evidence, an incomplete run without CPU evidence, or a runtime that cannot support reliable observation. |

`cpu_ops` is a sorted, deduplicated JSON array of ATen operator names and
torch-spyre fallback identifiers. An empty array alone does **not** establish
full Spyre execution. Historical rows without placement evidence remain unknown.

The observation scopes cover the adapter's prefill/decode driver for generative
models, the Spyre SentenceTransformer encode for embedding models (including
pooling/normalization), and both teacher-forced inference and free generation
for vision models. Host tensor work within those scopes, including masks and
token selection, counts as CPU computation. CPU checkpoint loading, stock HF
references, tokenization outside inference, and accuracy comparisons are excluded.
Storage allocation, data transfers and tensor metadata/view operations do not
count as computation. Embeddings and vision patch projections deliberately
computed on CPU are detected even when they do not emit fallback warnings.

This is evidence for the inputs and paths exercised by the weekly test, not a
guarantee about every possible input or arbitrary Python/NumPy code. The detector
uses PyTorch dispatch observation and torch-spyre runtime `FallbackWarning`s;
it does not infer device execution from profiler CPU events, which also include
host launches of Spyre kernels. PyTorch's `ignore_compile_internals` dispatch
contract preserves compilation and excludes tracing/constant folding. Runtimes
without that contract leave an otherwise clean result unknown.

To expose a boolean column from the active view (substitute the desired run ID):

```sql
SELECT
    subject AS model_name,
    status,
    if(run_props['fully_on_spyre'] = '', NULL,
       toBool(run_props['fully_on_spyre'] = 'True')) AS fully_on_spyre,
    run_props['cpu_ops'] AS cpu_ops
FROM spyre_v2.v_capability_results
WHERE component = 'hf-adapters'
  AND test_type = 'model_support'
  AND backend = 'spyre'
  AND run_id = toUUID('<weekly run UUID>')
ORDER BY model_name;
```

No ClickHouse DDL change is required: the new properties use the existing v2
map column. The legacy v1 table definitions are unchanged.

For an isolated manual run, create a personal ClickHouse sandbox with the v2
schema and configure its own login in repository secrets named
`<prefix>_HOST`, `_PORT`, `_USER`, `_PASSWORD` and `_DATABASE`. Dispatch
`push-to-clickhouse.yaml` with `clickhouse_db=dev` and
`clickhouse_sandbox_secret_prefix=<prefix>`. The sandbox login is selected as
one group for every job; missing credentials fail verification. Prefixes use
uppercase letters, digits and underscores. Omitting the prefix retains the
existing dev/prod selection. Top-K downloads/trending settings do not remove
the curated and eligible registry checkpoints from the scan.
