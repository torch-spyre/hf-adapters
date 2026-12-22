# Weekly CPU offloading audit

The weekly source audit reads the committed adapters and shared helpers at the
checked-out revision. It does not import adapters, load model weights, use Spyre,
or ingest runtime results. Developers do not add or maintain declarations in
adapter files and no PR check requires an offloading header.

The auditor sends tracked `hf_adapters/` Python source excerpts to the OpenAI
Responses API. It can read numbered source ranges and look up definitions, but
it cannot execute code or access other files. Each reported operation must cite
source the auditor read. A conclusive result also cites reviewed adapter source.
These safeguards verify that citations exist, not that the audit's conclusion
is correct. The artifact retains evidence and reasons for unknown audits.

Use `OPENAI_API_KEY` from an approved API project with access to the pinned
default model, or select a compatible Responses API model with the
`CPU_OFFLOADING_AUDIT_MODEL` repository variable. Configure that secret before
enabling the weekly workflow. No live audit runs without it.

```sh
python -m unittest discover -s utils/cpu_offloading/tests
python -m utils.cpu_offloading audit --output-dir audit-output
python -m utils.cpu_offloading render audit-output/snapshot.json --output-dir audit-output
```

Each audit emits `snapshot.json`, `CPU-Offloading.md` (by adapter), and
`CPU-Offloading-by-Operation.md` (descending adapter count). Counts describe
source declarations, not CPU calls or execution time. A manual workflow run
previews by default. The Monday 07:00 UTC run, or an explicit publish run on
`main`, writes to ClickHouse first and publishes both pages in one wiki commit.
An API failure or a wholly inconclusive snapshot does not replace the wiki.

## ClickHouse v2 history

The CPU-only ingest job uses the same v2 writer and production credentials as
the weekly scan, but a distinct `hf-adapters-source-audit` component so the
declarations never mix with hardware results. Each record carries the adapter,
source revision, audit model, evidence and workflow attempt. Do not infer device
execution from the capability status or use these records in correctness totals.

`sql/v_cpu_offloading_snapshots.sql` is the schema PR handoff for a view exposing
`snapshot_date`, `adapter`, and `cpu_ops`. It picks the latest complete audit for
each date, rather than mixing retries or keeping removed adapters from an older
audit of that date. `cpu_ops` is a JSON list; `[]` means no declared model
offloads and SQL `NULL` means unknown. Deploy that view through the
`torch-spyre/torch-spyre` v2 schema review and migration path. The workflow
inserts capability facts only; it does not run DDL.
