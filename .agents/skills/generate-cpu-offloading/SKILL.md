---
name: generate-cpu-offloading
description: Audit HF adapter source on demand and write the CPU Offloading wiki pages by adapter and by operation. Use when asked to generate, review, or explicitly publish the CPU Offloading wiki. Does not run models or edit adapters.
---

# Generate the CPU Offloading Wiki

Use source review, not runtime observations. Do not import or execute adapters,
load weights, use Spyre, call an AI API from a script, query ClickHouse, or write
declarations into adapter code. Write both Markdown pages directly. Preview is
the default; do not publish just because the user asks to generate wiki pages.

## Audit

1. Pin the source to one Git commit before reading. Default to the canonical
   `torch-spyre/hf-adapters` `main` tip; an explicit ref is allowed for previews.
   Read committed files at that revision, not a dirty checkout. Get the pinned
   commit's committer date in UTC, not the current date:
   `LC_ALL=C TZ=UTC git show -s --format=%cd --date='format-local:%b. %-d, %Y' "$audited_revision"`.
2. Inventory adapter modules matching `hf_adapters/hf_*.py` and entry points
   outside that pattern, such as `laya_backend.py` and `ultralytics_yolo.py`.
   Check the adapter registry and direct loaders for other entry points.
   Exclude `hf_common.py` and other shared helpers from the adapter inventory,
   not from the audit. Trace their offloads and attribute each one to the
   adapters whose supported inference paths reach it. Resolve all applicable
   config classes from the registry and task-specific maps; use architecture
   names when there is no config mapping, and `—` when neither is available.
3. Trace preparation and supported inference paths. Keep a coverage checklist
   in the review notes for each adapter: prefill, decode, and any other supported
   path (such as encoder-only inference, multimodal inputs, or speculative
   drafting). Mark each `reviewed` with its source call sites, `not applicable`
   with a reason, or `unresolved` with the missing evidence. Review prefill and
   decode independently even if they share a helper. Follow callbacks, wrappers,
   and shared helpers from each entry point. Look for CPU tensors, saved host
   weights, and pinned submodules such as `_spyre_cpu_submodules`, but follow
   each through to the actual computation. For stock forwards and shared
   helpers, verify which branches run, where their inputs and weights reside,
   and which operations they execute. Read dependency source only when it
   matches the pinned version and is available. If a branch depends on
   checkpoint metadata, check the relevant config or module manifest at an
   identified revision when available; do not load weights. Treat old reports
   as search hints, not evidence. For MoE paths, trace router projection,
   softmax, top-k selection, weight normalization, routing-tensor construction,
   and expert execution; check the device at each step. Exclude transfers
   alone, setup, masks and cache bookkeeping, ordinary token selection, CPU
   reference paths, and backend fallbacks.
4. Record a stable dotted operation ID and a pinned source link for each
   confirmed offload. Prefer a meaningful operation such as
   `rope.rotation_lookup` to the individual arithmetic inside it. Attribute a
   shared operation only to adapters that reach it. Use **No declared model
   offloads** only after reviewing the relevant paths and finding none. If no
   offload was confirmed and a supported path cannot be resolved, use **Unknown**.
   If there are confirmed operations but a supported path remains unresolved,
   list the confirmed operations and mark the row **Partial**. In either case,
   name the unresolved branch, call, or checkpoint variant and the specific
   evidence still needed. Do not mark a row partial merely because it has
   optional paths; trace them first. Never guess missing results to fill a table.

## Compare with the previous audit

Use the requested baseline, or the previous published audit if available.
Compare operation sets per adapter, not just counts. For each added or missing
adapter–operation pair, check the supported call path and placement at **both**
audited commits before describing the change. Classify the difference in the
review notes as a new CPU path in source, newly documented existing work, work
moved off CPU or removed from the supported path, a reporting correction (such
as a rename or earlier misattribution), or unverified if either source path
can't be resolved. Identify new or removed adapters separately. If no baseline
is available, say so rather than inferring a change from the current audit.

Regression example: At `a083904b` and `07b9321e`, both `hf_qwen3_5_moe.py` and
the Qwen4 path in `_qwen_commons.py` build a prefill routing tensor on CPU via
scatter. `hf_qwen4_vision_mm.py` reaches the same Qwen4 path. Finding CPU decode
routing alone leaves these reviews incomplete. The appearance of
`qwen.moe_prefill_routing_scatter` in the second audit is **newly documented**,
not a new CPU offload.

## Write and check both pages

- `CPU-Offloading.md`: Open with the audited revision, then one summary line,
  `CPU offloading rate over adapters: <confirmed>/<total> (<percent>%).`,
  counting partial rows as confirmed and adding the unknown count only when it
  is nonzero. Follow it with the link to the operation page, then the table.
  Put the scope statement (source review, not a runtime trace, and what it
  excludes) at the top of a closing **Scope notes** section, before the
  per-adapter notes. Sort by adapter name and use the columns
  **Adapter**, **Configuration**, and **Declared CPU-offloaded operations**.
  Link adapters and each confirmed operation to source at the audited revision.
- `CPU-Offloading-by-Operation.md`: Show the same revision and list each
  confirmed operation, its number of distinct adapters, and links to all of
  them. Sort by descending adapter count, then alphabetically by operation;
  sort each adapter list alphabetically. This is not a runtime call count.
- In both pages, give the full SHA and its UTC revision date on the same line:
  Audited revision: `a083904b25d3c248d81b621f02d0f2eafab3a763`. (Revision date: Dec. 22, 2026)
- Cross-link the pages using their wiki titles. Before handing them off, check
  that every supported path was reviewed or marked unresolved, all discovered
  adapters appear exactly once, source evidence resolves at the pinned revision,
  and the operation table inverts the confirmed pairs in the adapter table.
  Include confirmed findings from partial rows in both.
- Save the pages in a fresh temporary directory unless the user supplies an
  output directory. Report the directory, audited revision, any gaps, and the
  classified changes if a baseline was available. Do not commit generated
  reports to the adapter repository.

Only on an explicit request to publish, follow [the publish procedure](references/publish.md).
