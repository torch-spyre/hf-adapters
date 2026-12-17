# Weekly obsolete-workaround audit

`.github/workflows/audit-obsolete-spyre-workarounds.yml` runs every Monday at
06:35 UTC. It discovers potential adapter workarounds superseded by later
torch-spyre runtime changes and opens **new, uncovered candidates** as native
GitHub sub-issues of [#920](https://github.com/torch-spyre/hf-adapters/issues/920).
It can also be dispatched manually; manual runs default to a read-only preview.
Scheduling starts after the workflow is merged into the default branch.

The utility uses Python 3.11's standard library and the built-in GitHub token.
The initial inventory costs roughly one request per PR plus one per commented
issue/PR, which can exceed the token's hourly limit; the job then waits for the
window to reset (hence its 120-minute timeout).
It does not require an LLM credential, install torch-spyre, import model code or
run hardware tests. PR/push checks run its offline tests with read-only access.
Publishing runs always check out the repository's committed default branch and
torch-spyre main with full history. Publishing is serialized, and fork copies
cannot publish into this repository.

## Discovery and evidence

This automates a conservative source/history subset of the interactive
`audit-obsolete-spyre-workarounds` skill. AST analysis recognizes:

- Functional model operations with explicit CPU inputs/weight snapshots.
- Manual cube/GELU, LayerNorm and shift-matrix causal Conv1d rewrites.
- Matrix RoPE and image-token keep-factor multiplication.
- CPU feature injection using indexed assignment in place of masked_scatter.

Native support comes from the backend's compiled eager operator list and native
decomposition/lowering registrations, rather than matching documentation alone.
Candidates require a relevant later backend runtime change. Each result records
both repository SHAs, the triggering lines' provenance, native support source,
later commits, and direct/transitive runtime callers. Imports alone do not count;
public runner aliases and shared factories do. Results are sorted by distinct
affected adapter count, descending; each adapter counts once.

These are **potential removals**, not proof that an adapter can be retired.
Operator registrations can have dtype/layout/shape restrictions, and a later
commit can be a restricted extension or fix. Generated issues require checking
those guards and independent prepared-model validation on Spyre. Existing
LayerNorm NaNs and Conv1d parity failures must be resolved before removal.
The static index currently handles module-level functions and their factory
closures/public aliases; dynamic dispatch and unrecognized rewrite patterns can
be missed. Extend `signals()` and the caller index with offline regressions as
new patterns are identified.

## Duplicate detection

Before any issue is created, the job reads **every REST API page** of existing
issues and PRs with `state=all`, including comments and PR changed-file patches.
This includes open, draft, closed and merged PRs and both open and closed issues.
It does not use GitHub search's 1,000-result cutoff or a recent-only inventory.

Coverage requires removal/native-migration intent together with operation/helper
and adapter scope, or a PR diff removing/replacing the workaround. Original PRs
that merely introduce an adapter's workaround, context lines and signature-only
edits do not own its future removal. Diff matching uses exact identifiers in
code lines (not comments), and generic entry-point names such as `_run_forward`
never count as scope in prose. A helper file whose diff GitHub omits is
conservatively excluded; an omitted caller-file diff is not. An audit-generated
issue covers only the finding whose marker it carries, never a different finding
that shares its operation or adapters. The umbrella issue #920 does not itself
own every migration; its actual child issues are checked normally.
Matching is deliberately conservative and can suppress a new proposal when an
old record discusses the same scoped workaround. No closed issue is reopened,
and no duplicate is created merely because its previous PR was closed unmerged.

Each generated issue includes a stable operation/helper marker, independent of
line numbers and commit SHAs. Source excerpts are fenced code and backend commit
titles are code spans, so decorators and `(#123)` suffixes never ping users or
cross-link unrelated issues. Before each write the job refreshes records changed
since its previous read (starting from the initial inventory) and also
deduplicates within the run; the inventory is skipped when there are no
candidates. Partial/incomplete inventory or API errors fail the job. Rate-limit
rejections (403/429 with `retry-after` or an exhausted `x-ratelimit-remaining`)
wait for the reset and resend, since GitHub never processed them. Other POST
failures are not retried because a lost response could have created an issue.
If creation succeeds but attachment fails, the next run finds the marked open
issue and repairs its parent link instead of creating another issue.

## Run locally

Use full-history checkouts. The default command is read-only and still requires
GitHub authentication to perform the complete duplicate check:

```bash
GH_TOKEN="$(gh auth token)" python -m utils.obsolete_workarounds \
  --spyre-repo ../torch-spyre --spyre-ref origin/main \
  --output-dir audit-results
```

Add `--publish` to create/attach uncovered candidates. The workflow passes it
for weekly runs or an explicitly requested publishing dispatch. Reports are
written before publishing and after each issue creation/attachment. They are
uploaded as `obsolete-spyre-workarounds` for 90 days; `report.md` also goes into
the successful run's summary. `findings.json` records exclusions and issue URLs.
No adapter code is changed by the audit.

```bash
python -m unittest discover -s utils/obsolete_workarounds/tests -v
```

Tests use temporary Git repositories and fake GitHub responses. They cover
source/history discovery, committed-source isolation, transitive callers,
pagination, issue/PR exclusions, native hierarchy creation, race rechecks,
idempotence and recovery after partial publishing.
