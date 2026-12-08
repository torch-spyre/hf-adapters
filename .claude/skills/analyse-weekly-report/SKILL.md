---
name: analyse-weekly-report
description: >
  Per-hf_adapter regression analysis of the weekly Spyre model-support scan, for the
  generative, embedding or vision models: compare two v2 snapshots (spyre_v2, read through
  the clickhouse-query plugin, prod, read-only), find every adapter whose Spyre pass
  rate DROPPED largely, and explain each one in a sentence grounded in its
  failure_category shift and error clusters. Improvements are not analysed; only
  regressions. The answer is a single "7. PER-ADAPTER ANALYSIS" section in the
  weekly report's banner format, optionally saved with --output-file. Use when the
  user asks to run/analyse the weekly report, explain adapter rate changes, or say
  why an adapter started failing this week.
argument-hint: "[--mode generative|embedding|vision] [--prev YYYY-MM-DD --curr YYYY-MM-DD] [--min-delta PP] [--min-n N] [--output-file PATH]"
allowed-tools: Skill, mcp__plugin_clickhouse-query_clickhouse-prod__run_query, WaitForMcpServers, Write
---

# Weekly Spyre scan — per-adapter regression analysis

Compare two weekly-scan snapshots of the **generative** models (default), the
**embedding** models or the **vision** models (`--mode`), find the `hf_adapter`s whose Spyre pass rate
**dropped** a lot, and give the one-sentence reason for each. Improvements are
deliberately **not** analysed — we only care what broke.

The whole skill is **three or four small SQL queries** through the
**`clickhouse-query`** plugin, all answered inline (a few dozen rows each), plus the
reasoning in Step 4. It does **not** run or import `weekly_report.py`, needs no
Python and no repo checkout, and writes nothing but the optional `--output-file`.
The answer is one section, **`7. PER-ADAPTER ANALYSIS`**, in the weekly report's
banner format. For the full six-section week-over-week report (coverage, adapter
coverage, verified_on_spyre delta, categories, error patterns, adapter breakdown),
run `tests/spyre/weekly_generation/weekly_report.py` itself; it reads the same v2
tables, but needs a login that can read `spyre_v2`.

### Data source — v2 through `clickhouse-query`, never v1

- **v2 only.** Since PR #797 (2026-11-22) the weekly scan writes **only** to
  `spyre_v2` (`capability_runs`, read through the `v_capability_results` view,
  `test_type = 'model_support'`, `component = 'hf-adapters'`). The legacy v1
  `spyre.{generative,embedding}_model_spyre_support` tables are frozen at
  2026-11-17 (generative) / 2026-11-22 (embedding) and are not used.
- **Through the plugin only.** Every query goes through
  `mcp__plugin_clickhouse-query_clickhouse-prod__run_query` (prod, read-only user),
  with values bound as `params` (`{prev:String}`, `{adapters:Array(String)}`, …).
  Never read `.env` files or the plugin's config to hand-roll a connection; the
  repo's own `.env` login (`hf_user`) has no grant on `spyre_v2` anyway.
- **One snapshot = one run.** v2 rows key on `run_id` (all shards of one weekly scan
  share it). A run's `run_props['snapshot_date']` can span two dates (a run that
  crossed midnight), so Step 1 resolves dates to `run_id`s and everything after
  filters by `run_id`.
- **Mode = shard prefix.** Hub-scan rows carry a shard named
  `<mode>-x<cards>-shard-NNN` or `<mode>-prefilter-shard-000`.
  `run_props['model_type']` is empty on runs before 2026-11-28, so filter on the
  shard prefix, and keep the shard regex so per-build JUnit rows
  (`junit-model-support`, …) never leak in.
- **v2 rows → models.** v2 stores one row per (model, backend). The queries pivot
  them to one row per model: `subject` is the model, `name` the adapter (`'unknown'`
  → `(no adapter)`), `fail_reason` the failure category, `run_props['error']` the
  error. If a model was written twice in one run (a re-run job), the latest `ts`
  wins per backend.

## Usage — print the parameter hints instead of running

Before doing anything else, look at `$ARGUMENTS`. If — and only if — the user is
asking *how to use the skill* rather than to run it, print the usage block below
and **stop**: do not touch ClickHouse, do not write any file. Treat it as a help
request when `$ARGUMENTS`, after trimming whitespace, is any of:

- empty (no arguments at all), or
- exactly `help`, `-h`, `--help`, `?`, or `usage` (case-insensitive), or
- prose that plainly asks about the parameters rather than for a run — e.g.
  "what are the options", "what flags does this take", "hints on the parameters",
  "how do I use this".

Anything that carries a real run instruction — a `--mode`, a date, a threshold, an
output path, or prose like "run the embedding report" — is **not** a help request:
run the analysis normally (Step 0 onward). When in doubt between "asking about a
parameter" and "asking for a run", prefer printing the help.

Print the hints as a single ```text``` fenced block, in this shape (this is the
canonical source for what each flag means — keep it in sync with `## Parameters`
below if either changes):

```text
/analyse-weekly-report — weekly Spyre scan per-adapter regression analysis

USAGE
  /analyse-weekly-report [--mode generative|embedding|vision]
                         [--prev YYYY-MM-DD --curr YYYY-MM-DD]
                         [--min-delta PP] [--min-n N]
                         [--output-file PATH]
  /analyse-weekly-report help        show this help and exit (no query runs)

PARAMETERS
  --mode generative|embedding|vision
                               Which models to analyse. Default: generative.
  --prev / --curr YYYY-MM-DD   The two snapshots to compare (older=prev,
                               newer=curr). Given together or not at all;
                               omitted → the two most recent v2 scan runs of
                               the chosen mode.
  --min-delta PP               Regression threshold in percentage points.
                               Default: 10.
  --min-n N                    Minimum denominator in BOTH snapshots for an
                               adapter to be analysed (suppresses tiny-sample
                               noise). Default: 10.
  --output-file PATH           Also write section 7 as plain text to PATH
                               (overwrites if it exists). Default: print only.

NOTES
  • Reads spyre_v2 (prod) through the clickhouse-query plugin, read-only;
    never writes the DB, never commits.
  • Only regressions (pass rate DROPPED) are analysed; improvements are not.
  • v2 snapshots before 2026-11-28 hold only the first 90-model batch per
    shard (hf-adapters #883): such a comparison is a sample, not the scan.
  • Dates/thresholds/paths named in prose are mapped onto these flags.
```

## What "the rate" means

For one adapter, over the models of one snapshot:

- **Denominator**: models with that adapter, **excluding infrastructure failures**
  (`failure_category` in `hardware_exception` / `worker_crashed` /
  `worker_timeout`). Their verdict is about the infra, not the model, so they must
  not count for or against the adapter.
- **Numerator**: those models that **passed on the `spyre` backend**.
- **Rate** = numerator / denominator, as a percentage. A change is measured in
  **percentage points (pp)**, `curr_rate − prev_rate`.

Models with no adapter fall under `(no adapter)` — it is not an adapter, so never
write a per-adapter explanation sentence for it.

## Parameters

If `$ARGUMENTS` is a help request rather than a run instruction, do **not** read
this section as run flags — print the usage block above and stop. Otherwise,
`$ARGUMENTS` may carry:

- `--mode generative|embedding|vision` — which models to analyse. Default
  **generative**. It is the `mode` query parameter (the hub-scan shard prefix, i.e.
  the `ModelType` value) in every query. If the user names the model kind in prose
  ("for embeddings", "the VLMs"), map it here.
- `--prev YYYY-MM-DD --curr YYYY-MM-DD` — the two snapshots to compare. If
  omitted, use the two most recent v2 scan runs **of the chosen mode** (older =
  prev, newer = curr). `--prev` and `--curr` go together or not at all.
- `--min-delta PP` — the "largely dropped" threshold in pp. Default **10**.
- `--min-n N` — minimum denominator, in **both** snapshots, for an adapter to be
  analysed. Default **10**. This suppresses tiny-sample noise (17/26 → 16/21 swings
  double digits on a handful of models and means nothing).
- `--output-file PATH` — also write section 7 (plain text) to `PATH`. Default:
  unset (print only). See Step 5.

If the user names dates, a threshold, a sample floor, or an output path in prose,
map them onto these; otherwise use the defaults and say so in the output.

## Step 0 — Load the `clickhouse-query` skill and check the connection

Invoke the **`clickhouse-query:clickhouse-query`** skill (Skill tool) before the
first query and follow its rules (prod, read-only, no `.env`). If the
`mcp__plugin_clickhouse-query_clickhouse-prod__run_query` tool is not in the tool
list, call `WaitForMcpServers` for `plugin:clickhouse-query:clickhouse-prod`; if it
still is not connected (or asks for `CLICKHOUSE_PROD_MCP_TOKEN`), **stop** and tell
the user — never fall back to the v1 tables or the repo's `get_client()`.

## Step 1 — Resolve the two snapshots to v2 runs

`run_query` with `params: {"mode": "<MODE>"}`:

```sql
SELECT toString(run_id) AS run_id,
       max(run_props['snapshot_date']) AS snapshot_date,
       min(run_props['snapshot_date']) AS first_date,
       uniqExact(subject) AS models,
       uniqExactIf(shard, shard NOT LIKE '%-prefilter-%') AS scan_shards,
       max(ts) AS last_ts
FROM spyre_v2.v_capability_results
WHERE test_type = 'model_support' AND component = 'hf-adapters'
  AND match(shard, '^(generative|embedding|vision|vlm)-(x[0-9]+|prefilter)-shard-[0-9]+$')
  AND splitByChar('-', shard)[1] = {mode:String}
GROUP BY run_id
HAVING scan_shards > 0
ORDER BY snapshot_date DESC, last_ts DESC
LIMIT 12
```

`HAVING scan_shards > 0` drops runs that wrote only the prefilter shard (all
`model_too_large`, nothing tested) — they are not a scan.

- **No `--prev`/`--curr`:** curr = the first row, prev = the second.
- **Dates given:** pick the run whose `snapshot_date` **or** `first_date` equals each
  date; if several runs match one date, take the one with the most `models` and say
  so; if none matches, stop and list the dates that do exist.
- **Partial-data warning:** if either chosen run's `snapshot_date` is before
  **2026-11-28**, its v2 rows hold only the first 90-model batch of each shard
  (hf-adapters #883, fixed by PR #797). Put a one-line warning in section 7 — the
  rates are a sample of the scan, not the scan.

Keep each run's `run_id`, `snapshot_date` and `models` for the section 7 header.

## Step 2 — Per-adapter pass-rate table

`run_query` with `params: {"prev": "<PREV_RUN_ID>", "curr": "<CURR_RUN_ID>", "mode": "<MODE>"}`:

```sql
WITH b AS (
  SELECT run_id, subject, backend,
         argMax(status, ts) AS st, argMax(fail_reason, ts) AS fr, argMax(name, ts) AS nm
  FROM spyre_v2.v_capability_results
  WHERE test_type = 'model_support' AND component = 'hf-adapters'
    AND run_id IN (toUUID({prev:String}), toUUID({curr:String}))
    AND match(shard, '^(generative|embedding|vision|vlm)-(x[0-9]+|prefilter)-shard-[0-9]+$')
    AND splitByChar('-', shard)[1] = {mode:String}
  GROUP BY run_id, subject, backend),
m AS (
  SELECT if(run_id = toUUID({prev:String}), 'prev', 'curr') AS snap, subject,
         coalesce(nullIf(any(nm), 'unknown'), '(no adapter)') AS adapter,
         maxIf(st = 'passed', backend = 'spyre') AS ok,
         anyIf(fr, fr != '') AS fc
  FROM b GROUP BY snap, subject)
SELECT adapter,
       countIf(snap = 'prev' AND ok) AS prev_pass, countIf(snap = 'prev') AS prev_n,
       countIf(snap = 'curr' AND ok) AS curr_pass, countIf(snap = 'curr') AS curr_n,
       if(prev_n > 0 AND curr_n > 0,
          round(100 * curr_pass / curr_n - 100 * prev_pass / prev_n, 1), NULL) AS dpp
FROM m
WHERE fc NOT IN ('hardware_exception', 'worker_crashed', 'worker_timeout')
GROUP BY adapter
ORDER BY dpp ASC NULLS LAST, adapter
```

The worst drops come first. `dpp` is `NULL` for an adapter absent from one of the
two snapshots.

## Step 3 — Select the adapters that regressed "largely"

From the Step 2 table, an adapter is a **largely-regressed** adapter when **both**
hold:

- `dpp <= -(--min-delta)` (default: a drop of 10pp or more — a one-sided test, not
  `abs(dpp)`), and
- `prev_n >= --min-n` **and** `curr_n >= --min-n` (default 10).

Adapters that *rose* are **not** selected and are **not** analysed — ignore them
entirely. Handle the edge buckets explicitly:

- **New / gone adapter** (`dpp` is `NULL`): no rate to compare in one snapshot, so
  not a regression — do not analyse it.
- **`(no adapter)`**: never analysed, whatever it does.
- **Dropped but below `--min-n`**: fell ≥ `--min-delta` but has fewer than
  `--min-n` models in either snapshot — too small to trust. Name it in one short
  "small-sample regressions (not analysed)" line, without an explanation.

If nothing is selected, skip Step 4 and go to Step 5.

## Step 4 — Explain each regressed adapter

One query for all selected adapters. `run_query` with
`params: {"prev": "<PREV_RUN_ID>", "curr": "<CURR_RUN_ID>", "mode": "<MODE>", "adapters": ["hf_x", "hf_y"]}`:

```sql
WITH b AS (
  SELECT run_id, subject, backend,
         argMax(status, ts) AS st, argMax(fail_reason, ts) AS fr,
         argMax(name, ts) AS nm, argMax(run_props['error'], ts) AS err
  FROM spyre_v2.v_capability_results
  WHERE test_type = 'model_support' AND component = 'hf-adapters'
    AND run_id IN (toUUID({prev:String}), toUUID({curr:String}))
    AND match(shard, '^(generative|embedding|vision|vlm)-(x[0-9]+|prefilter)-shard-[0-9]+$')
    AND splitByChar('-', shard)[1] = {mode:String}
  GROUP BY run_id, subject, backend),
m AS (
  SELECT if(run_id = toUUID({prev:String}), 'prev', 'curr') AS snap, subject,
         coalesce(nullIf(any(nm), 'unknown'), '(no adapter)') AS adapter,
         maxIf(st = 'passed', backend = 'spyre') AS ok,
         if(anyIf(fr, fr != '') = '', 'none', anyIf(fr, fr != '')) AS fc,
         any(err) AS err
  FROM b GROUP BY snap, subject),
f AS (
  SELECT * FROM m
  WHERE adapter IN {adapters:Array(String)} AND NOT ok
    AND fc NOT IN ('hardware_exception', 'worker_crashed', 'worker_timeout')),
s AS (
  SELECT adapter,
         arrayFirst(x -> trimBoth(x) != '', splitByChar('\n', err)) AS l0,
         replaceRegexpAll(replaceRegexpAll(replaceRegexpAll(replaceRegexpAll(
           replaceRegexpAll(replaceRegexpAll(replaceRegexpAll(trimBoth(l0),
             'https?://\\S+', '<url>'),
             '0x[0-9a-fA-F]+', '0xADDR'),
             '\\b[\\w.\\-]+/[\\w.\\-]+\\b', '<repo>'),
             '\'[^\']{0,80}?\'', '\'…\''),
             '"[^"]{0,80}?"', '"…"'),
             '`[^`]{0,80}?`', '`…`'),
             '\\b\\d+(?:\\.\\d+)+\\b', 'VER') AS s1,
         replaceRegexpAll(replaceRegexpAll(s1, '\\[[^\\[\\]]*\\]', '[…]'), '\\([^()]*\\)', '(…)') AS s2,
         replaceRegexpAll(replaceRegexpAll(s2, '\\[[^\\[\\]]*\\]', '[…]'), '\\([^()]*\\)', '(…)') AS s3,
         replaceRegexpAll(replaceRegexpAll(s3, '\\[[^\\[\\]]*\\]', '[…]'), '\\([^()]*\\)', '(…)') AS s4,
         replaceRegexpAll(replaceRegexpAll(s4, '\\[[^\\[\\]]*\\]', '[…]'), '\\([^()]*\\)', '(…)') AS s5,
         substringUTF8(trimBoth(replaceRegexpAll(replaceRegexpAll(s5, '\\b\\d+\\b', 'N'), '\\s+', ' ')), 1, 100) AS sig
  FROM f WHERE snap = 'curr' AND err != '')
SELECT * FROM (
  SELECT 'category' AS kind, adapter, fc AS item,
         countIf(snap = 'prev') AS prev, countIf(snap = 'curr') AS curr
  FROM f GROUP BY adapter, fc
  UNION ALL
  SELECT 'cluster' AS kind, adapter, sig AS item, 0 AS prev, count() AS curr
  FROM s GROUP BY adapter, sig)
ORDER BY adapter, kind, curr DESC
LIMIT 5 BY adapter, kind
```

Per adapter it returns:

- `category` rows — the adapter's **non-infra failing** models per
  `failure_category`, `prev → curr` (top 5 by current count);
- `cluster` rows — the top 5 **normalized error clusters** among the current
  snapshot's non-infra failures. The `s1`…`sig` chain is the weekly report's
  `normalized` clustering, ported to SQL: on the error's first non-empty line it
  erases URLs, hex addresses, repo ids, quoted literals and versions, collapses
  `[…]`/`(…)` spans, and turns bare integers into `N`, so errors describing the same
  fault land in one cluster. If `weekly_report.py`'s `_NORMALIZE_SUBS` changes,
  re-sync this chain.

A category that went to 0 in curr does not appear in the top 5 by curr if the
adapter has more than five categories; when the drop is unexplained by the rows
shown, re-run the query with `ORDER BY adapter, kind, abs(curr - prev) DESC`.

Read the two together:

- The **failure_category** with the largest **positive** delta (`curr − prev`) is
  almost always the driver — a new wave of failures in one category. Watch for the
  case where the rate dropped for a *denominator* reason (the model set grew, adding
  failing checkpoints) rather than an existing model breaking — say so.
- The **error clusters** name the concrete fault behind that category. Mention the
  literal detail — a version, a package name — only when it is the point.
- A pre-filter category (`quantized_model`, `moe`, `not-implemented-adapter`,
  `model_too_large`) moving usually means the *set of models* shifted, not that the
  adapter's behaviour changed — say so rather than implying a code regression.

Then write **one sentence** per regressed adapter, of the shape:

> `hf_gemma3` fell −33pp (33% → 0%) because `test_execution_exception` exploded
> 3 → 338 — a new `InductorError: Unsupported modular coordinate expression`
> compile fault; every Gemma-3 checkpoint that used to pass now fails to compile.

Order the regressions worst-first. If a regression has no clear single driver (the
deltas are spread across categories, or the counts are a handful of models), say
that honestly rather than forcing a cause.

## Step 5 — Format section 7 and present it

Section 7 uses the weekly report's banner format: a `═`×72 rule, the title, a `─`×72
rule, then a body indented two spaces. Its parts:

- `Mode`, and the two snapshots: date, short run id (first 8 chars) and model count.
- The partial-data warning from Step 1, if it applies.
- One line naming the thresholds in force and whether they were defaults or
  user-supplied.
- **Regressions** (dropped ≥ `--min-delta`, n ≥ `--min-n` in both), worst-first:
  one sentence each, per Step 4. If none, `Regressions (≥Npp): none`.
- Optionally one **small-sample regressions (not analysed)** line. Skip it if there
  are none.
- Optionally one closing line if there is a single cross-cutting takeaway (e.g. a
  shared root-cause fault). Skip it if there is nothing to add.

Do **not** include improvements, and do not paste the Step 2 table unless the user
asks.

```text
════════════════════════════════════════════════════════════════════════
7. PER-ADAPTER ANALYSIS
────────────────────────────────────────────────────────────────────────
  Mode: generative
  Snapshots: 2026-11-28 (run 1a5d0aa4, 1730 models) → 2026-12-05 (run 23a448ef, 1808 models)
  Thresholds: min-delta 10pp, min-n 10 (defaults)
  Regressions (≥10pp):
    • hf_gemma3 −33pp (33% → 0%) — test_execution_exception exploded 3 → 338
      (InductorError: Unsupported modular coordinate expression); a compile-time
      break, not a model-set change.
    • hf_llama −11pp (35% → 24%) — same InductorError fault; +5 test_execution_exception.
  Note: both regressions share one Spyre backend lowering fault.
```

When nothing regressed:

```text
════════════════════════════════════════════════════════════════════════
7. PER-ADAPTER ANALYSIS
────────────────────────────────────────────────────────────────────────
  Mode: generative
  Snapshots: 2026-11-28 (run 1a5d0aa4, 1730 models) → 2026-12-05 (run 23a448ef, 1808 models)
  Thresholds: min-delta 10pp, min-n 10 (defaults)
  Regressions (≥10pp): none
```

Present section 7 to the user as one plain ```text``` fenced block (no
`<details>` wrapper), so its banner and alignment render monospaced.

### If `--output-file PATH` was given

Also write section 7 to `PATH` with the Write tool — the same text as the fenced
block, without the Markdown fence. If `PATH` exists it is overwritten; say so. Then
tell the user the path and byte/line count on one line. The chat reply is unchanged.

## Notes and guardrails

- **Read-only.** The skill only *queries* ClickHouse, through the `clickhouse-query`
  plugin's read-only prod MCP; it never writes to the database and never commits.
  On disk it writes nothing except `--output-file PATH` when given.
- **Small results.** Every query returns at most a few dozen rows, inline. Never
  fetch per-model rows into the conversation; if a new need seems to require that,
  aggregate in SQL instead.
- **Same models in every step.** Steps 2 and 4 use the same `b`/`m` pivot and the
  same two `run_id`s from Step 1, so the rates and the explanations describe the
  same data. If you change the pivot in one query, change it in the other.
- **Mode.** `--mode embedding` / `--mode vision` changes only the `mode` parameter.
  Vision (`kind="vlm"` image+text → text models, PR #855) is scanned with a smaller
  top-K; if Step 1 returns fewer than two runs for it, stop and say how many exist
  rather than comparing anything. The embedding side
  is dominated by a few large adapters (`hf_bert`, `hf_xlm_roberta`, `hf_mpnet`,
  `hf_modernbert`); its many single-model adapters usually fall below `--min-n` and
  land in the small-sample line — that is expected, not a bug.
- **v2 caveats.** v2 counts include the prefilter shard's `model_too_large` models
  (never tested on Spyre; they sit in `(no adapter)` or their adapter's
  denominator). Snapshots before 2026-11-28 are first-batch samples (#883). If the
  MCP tool is missing, unauthenticated or errors, stop and report it plainly — do
  not fall back to v1 and do not fabricate numbers.
- Never invent a cause. Every explanation sentence must trace to a category delta
  or an error cluster you actually saw in Step 4's output.
