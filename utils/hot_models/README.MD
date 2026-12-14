# Hot Hugging Face models

A live, explainable **top 20 base-checkpoint ranking** by default, not a quality leaderboard.
Nothing is hard-coded for Qwen or any other publisher. The script discovers current
models from Hugging Face's public API and gives base checkpoints credit for their
observed derivative ecosystem. It covers all tasks by default, including multimodal
models (which a `text-generation`-only query would miss).

## Run

```sh
cd utils/hot_models
uv sync
uv run python hot_models.py --refresh
```

`uv sync` creates the local `.venv` and installs the locked dependencies. No model
weights are downloaded and no GPU is needed. Public metadata works without login;
an optional `HF_TOKEN` environment variable can improve API rate limits. Tokens are
never included in reports or the public-response cache.

Normal execution ends by updating the
[Model Radar wiki page](https://github.com/torch-spyre/hf-adapters/wiki/Model-Radar)
and the [Model Ranking guide](https://github.com/torch-spyre/hf-adapters/wiki/Model-Ranking)
in one wiki commit. The guide is maintained in `Model-Ranking.md` beside the script,
independently of `--output-dir`, and contains the formula and fixed-snapshot Qwen
worked examples. Every generated Radar includes a visible link to it. Refreshing
the live Radar does not recalculate the guide's historical examples. `--no-publish`
leaves both wiki pages untouched.
It no longer writes `latest.csv`. It also saves a terminal table, a local
`Model-Radar.md` preview, `latest.json`, and a timestamped JSON report in the
**current working directory**. `--output-dir PATH` overrides the local output
location, not the target wiki. JSON includes score components, derivative examples,
coverage limits, and all scanned checkpoints, not just the requested top N.

`--top N` controls the number of reported models (default: 20), including when
enriching or reranking saved reports. Saved reports can only return models already
in their candidate cohort. For more than 40 models, also increase
`--ecosystem-candidates` to at least N.

Every ranked checkpoint also includes purpose, model type, specialization, input
and output modalities, multimodality, parameter size in billions, dense/MoE
architecture (for generative models), embedding vector type, and additional notes.
The `url` column links directly to the base checkpoint on Hugging Face.
Descriptions are derived from Hub task/tags, the full `config.json` and the
publisher's model card. The Hub API's config summary omits many architecture
fields, so the utility fetches the actual configuration separately.
These labels do not change the popularity score.
The default ordering does reflect your preferences: general-purpose and
coding/agentic models share first priority, then other models, with Image, Audio,
Video and Medical classes sharing last priority.

```sh
uv run python hot_models.py --top 20 --refresh
uv run python hot_models.py --top 10
uv run python hot_models.py --task text-generation --refresh
uv run python hot_models.py --include Qwen/Qwen4-35B-A3B --refresh
uv run python hot_models.py --candidate-limit 500 --ecosystem-candidates 100 --derivative-limit 1000 --refresh
uv run python hot_models.py --help
uv run python hot_models.py --enrich-existing latest.json
uv run python hot_models.py --rerank-existing latest.json
uv run python hot_models.py --rerank-existing latest.json --top 20
uv run python hot_models.py --rerank-existing latest.json --ranking-mode popularity
uv run python hot_models.py --top 20 --output-dir ./reports --refresh
uv run python hot_models.py --top 20 --refresh --no-publish
```

`--include` guarantees investigation, **not** a rank or a score boost. A task filter
restricts discovery, not derivative scans, since a base can spawn other task types.
The response cache lives in `.cache/hf` and defaults to a one-hour TTL. Use
`--refresh` whenever you want freshly requested data; Hub counters themselves may
be updated asynchronously. Re-running without it reuses valid cached API pages.
`--enrich-existing` updates descriptions and applies the selected ranking policy
while preserving raw scores, popularity counters, and the data-collection timestamp. The separate
`profile_enriched_at` timestamp records when the descriptions were enriched.
`--rerank-existing` reorders an already described report without querying Hugging
Face, but still publishes to the wiki by default. Add `--no-publish` for a fully
offline rerank and local preview. `ranking_applied_at` records when the ranking
policy was applied. `last_executed_at` records this execution, separately from
the original `generated_at` data-collection timestamp. These dates remain in JSON;
the wiki uses GitHub's built-in page edit metadata instead of repeating them.

## Wiki publishing

Local publishing requires Git and write access to the hf-adapters wiki. With
GitHub CLI installed, the script uses its credential helper, without embedding
credentials in clone URLs or command arguments. Authenticate once if needed:

```sh
gh auth login --hostname github.com
```

If GitHub CLI is not installed, Git uses your configured credential helper.
The script clones the wiki into a temporary directory, replaces only
`Model-Radar.md`, commits that page with a local bot identity, and pushes normally.
Other wiki pages are untouched. It never force-pushes; rejected pushes and
authentication failures fail the run while preserving the local Markdown/JSON.
The Model Radar page is fully generated: direct edits to that page are replaced
on the next successful execution.

`wiki_publish.py` defines `WIKI_COLUMNS`, the single ordered list controlling the
HTML table. Model names are linked to Hugging Face instead of duplicating a
URL column. The six columns contain model ID, type, rounded size,
architecture/embedding-vector type, Info and Score,
in that order. Info starts with the model's purpose, followed by its
notes and a suffix labeled **Raw stats:** listing base likes and 30-day downloads.
Click a Score to see the signal inputs, cohort maxima,
normalized values, weighted point contributions, family-download calculation
and purpose-group ordering. Scores display without a `/ 100` suffix. Base
counters remain raw counts, not normalized scores or the age-adjusted family
download proxy used for ranking. Info is hidden in an expandable
cell. Specialization, multimodality, lineage adoption and
preference ranks remain in JSON, not separate wiki columns.
The page starts directly with the table, without generated headings.
Model-reading notes appear as a bullet
alongside ranking explanations in **Ranking and interpretation**. This panel,
**Refresh**, **Coverage warnings** and all expandable table cells are collapsed
by default. Cell content and model-link text are HTML-escaped so model-card text
cannot inject markup or break the table.

## Weekly GitHub Action

`.github/workflows/model-radar.yml` runs every **Monday at 06:00 UTC**, on relevant
pushes to `main`, and manually through **Actions → Model Radar → Run workflow**.
Manual runs accept a top-model count from 1 to 40 (default: 20). The workflow
must be merged into the default branch before the weekly schedule is active.
GitHub schedules can be delayed; JSON records the actual execution timestamp,
and GitHub shows when the wiki page was last edited.

The Action runs offline tests first, installs this utility's own locked
dependencies, and requests fresh Hugging Face metadata with `--refresh`.
The publishing job has `contents: write` and supplies the built-in
`GITHUB_TOKEN` to GitHub CLI as `GH_TOKEN`; no personal token is stored. The
existing optional `HF_TOKEN` secret improves Hub access/rate limits. Pull-request
runs test only, have read-only repository permissions, and never publish.
Concurrent publishing runs are serialized. Markdown/JSON are retained as
workflow artifacts for 30 days, including when publishing fails.

The local `pyproject.toml` and `uv.lock` keep this utility's Python environment
independent of the parent repository: Python 3.11+ and `httpx` are sufficient;
no PyTorch, Spyre runtime, or model weights are needed. Keep `model_profiles.py`
and `wiki_publish.py` beside `hot_models.py`; they provide model profiling and
wiki rendering/publishing respectively.

To run from another directory using this utility's local environment:

```sh
/path/to/hf-adapters/utils/hot_models/.venv/bin/python /path/to/hf-adapters/utils/hot_models/hot_models.py --top 20
```

The wiki is updated, and Markdown/JSON are written to the directory where you
invoke that command. Generated previews, JSON reports, caches, and virtual
environments are local outputs, not files to commit. The utility's `uv.lock` is
committed for reproducible automated installs.

## Offline tests

From `utils/hot_models`, after `uv sync`:

```sh
uv run python -m unittest discover -s tests -v
```

These tests use synthetic metadata, mock HTTP responses and mocked wiki Git
operations; they neither query Hugging Face nor modify the wiki or require a GPU.

## Purpose preferences

`--ranking-mode general-first` is the default. It sorts by priority tier first and
uses the original popularity score within each tier:

1. General-purpose generative models, including general multimodal assistants
   and coding/software-engineering and agentic models, ranked together by score.
2. Other models (including embeddings) and insufficiently described models.
3. Four separate classes at equal priority: Image (including graphics/SVG and
   specialized vision), Audio (including speech/music), Video (including video
   with synchronized audio), and Medical/healthcare. Popularity ranks models
   across all four classes without favoring one specialist class over another.

Medical specialization takes precedence over media classification. Otherwise,
mixed-media specialists are assigned to Video before Audio, and Audio before
Image. These are classification rules, not additional ranking preferences.
Known perception tasks, including voice-activity detection and human-pose
estimation, use their media classes; inferred perception input modalities provide
a fallback when the task is missing. General multimodal assistants and embeddings
are not reclassified solely from their input modalities.

This is a strict purpose-first ordering, not a small popularity bonus. A medical
model cannot outrank a general-purpose model just because it has more likes.
Specialists remain in `all_ranked_models`; they are demoted, not excluded.
Supporting images, audio or video as inputs does **not** demote a general-purpose
text-generating assistant. Media-only generation is treated as specialized.

`rank` is the preference-aware position; `popularity_rank` preserves the pure
popularity order. The existing `score` and `score_breakdown` remain unmodified.
JSON also includes `preference_group`, `preference_tier` and `preference_reason`;
these diagnostic fields are omitted from the wiki table.
The merged priority group is `general-purpose`; the profile's `specialization`
still distinguishes coding/agentic models. `ranking_policy.groups_by_priority_tier`
records which classes share a priority tier.
Use `--ranking-mode popularity` to restore a pure popularity ranking.

On fresh collections in general-first mode, 75% of the targeted-scan shortlist is
reserved for broad generative pipeline tags, and the remaining slots are filled
from the overall popularity order. This prevents media-only candidates from
crowding out broad assistants before their model-card purposes are examined.
The full purpose preference is applied after profile enrichment. Re-ranking a
saved report uses its existing candidate cohort and does not discover new models.

## Model information

- `model_type` describes the primary role: generative, embedding,
  decision/discriminative (classification/reranking), decision/policy (actions),
  perception, predictive, masked-language, or unknown. A generative assistant that
  can answer classification questions is not thereby labeled a policy model.
- `purpose` and `specialization` distinguish broad assistants from medical,
  SVG/vector-graphics, coding/agentic, video/audio, and other task-specific models.
  The authoritative pipeline tag takes priority over incidental tags: an image-
  to-text generator with a `feature-extraction` tag is not relabeled an embedder.
- `input_modalities` and `output_modalities` are distinct. `is_multimodal` means
  multiple supported input/media modalities or an explicitly cross-modal task/card
  declaration; a speech transcription output alone does not imply a general
  multimodal assistant. An `any-to-any` tag alone does not prove every modality.
- The wiki starts with linked model ID, type and rounded size,
  followed by architecture/embedding-vector type, expandable Info
  (purpose followed by notes, then **Raw stats:** with base likes and 30-day
  downloads)
  and an expandable Score as the final column. Ranking and ecosystem
  diagnostics remain available in JSON rather than appearing as table columns.
  The wiki's Size shows positive sizes below one billion in millions with an `M`
  suffix, rounded to the nearest integer (for example, `23M`, `110M` and `490M`).
  Sizes below one million use up to three significant digits instead of rounding
  to zero. Sizes from one billion use a `B` suffix, rounded to the nearest integer.
  Values above 1,000 billion use trillions with a `T` suffix, rounded to one decimal
  place with trailing zeros omitted. Halves round up in all three units (for
  example, `23M`, `35B`, `26B` and `2.8T`). JSON retains the precise
  `parameters_b` value, which prefers a checkpoint-specific publisher parameter
  declaration. Ambiguous family descriptions listing multiple total sizes are
  not used; a matching checkpoint specification takes precedence over explicit
  `Parameters:` / `Total parameters:` labels, which in turn take precedence over
  prose. Ambiguous explicit declarations do not fall through to prose. Soft line
  breaks within a paragraph are joined while blank lines, headings and list items
  remain boundaries. Prose contributes only parameter-qualified sizes or
  coordinated lists ending in "parameters", not token counts or unrelated
  comparison sizes. Shared final units are expanded right to left: `8 and 70B`
  means 8B and 70B, while `0.5 to 72 billion` denotes multiple sizes. Mixed-unit
  lists retain each explicit unit, and a final explicit unit is required.
  When an unambiguous declaration is unavailable,
  the Hub safetensors element count is used, matching its displayed model size.
  This fallback is also retained for quantized checkpoints rather than leaving a
  known Hub-reported size blank. It is an approximation, not an independently
  verified logical parameter count: packing/scales can affect the count, and this
  caveat is included in `additional_info`. An em dash means no size source was available,
  not zero. JSON retains `parameter_count_source` and
  `stored_tensor_elements_b`; `additional_info` flags substantial discrepancies.
- `active_parameters_b` is separate from the full model size. Dense models may
  have a publisher-defined effective count rather than an active count; this stays
  separate as `effective_parameters_b` in JSON and is explained in Info.
  Shared model-card specification tables are matched to the checkpoint's variant
  before extracting counts, architecture, and modalities.
- `architecture` is Dense, MoE, or unknown, independently of model task. Embedding
  `embedding_vector_type` is single-vector, multi-vector, unknown, or
  not_applicable, based on explicit output/pooling/late-interaction descriptions
  or tags. Architecture and vector type are not guessed from missing metadata.
  Arch displays both architecture and vector type for embeddings. BGE-M3's
  XLM-RoBERTa backbone and ModernBERT are Dense; non-generative tasks can also use
  MoE, as with Qwen-Audio-3.1-Jev's expert-based backbone.
  MoE detection checks expert counts and aliases in recognized nested language,
  decoder, talker and component configurations, plus explicit MoE names/tags.
  Gemma4's `enable_moe_block` switch distinguishes enabled and disabled variants
  without hiding expert-based components elsewhere in the configuration.
  Verified Dense types with a complete config take priority over shared cards
  mentioning MoE siblings or comparison baselines. Empty expert fields do not
  imply MoE, but unfamiliar nonempty expert fields prevent a Dense inference.
  Wan's Dense rule is restricted to the verified `WanModel`/`ti2v` variant, not
  the entire family. Model-card descriptions such as "dense 2B Transformer" and
  "Dense Causal Transformer" are recognized; dense region captioning is not.
  Absence of expert fields alone never establishes that an unfamiliar custom
  architecture is Dense. A small explicit registry covers checkpoints with
  unavailable or nonstandard configs whose publisher implementations were
  statically reviewed. These fallbacks retain their source URLs and cannot
  override positive expert evidence or unresolved expert fields.
  When the root config returns HTTP 404, Diffusers repositories are inspected
  through `model_index.json` and a declared transformer/unet config. Gated 401/403
  responses are not bypassed. Missing task tags can be recovered from explicit
  task tags, generation architecture classes, or verified publisher information;
  unidentified model purpose stays unknown, not automatically non-generative.
  A missing/unreadable config adds a coverage warning; available API/card evidence
  still provides a fallback.
- JSON includes the source URLs and rule evidence for each description. These are
  automatic, conservative labels, not an independent certification of capabilities.
  Only public cards/configuration/metadata are fetched; no model code or weights
  are executed.

## Ranking

1. Union the top 200 repositories from each of four feeds: current trending score,
   last-30-day downloads, cumulative likes, and creation date. Deduplicate by ID.
2. Fetch missing ancestors, follow explicit `baseModels`, model-card `base_model`,
   and `base_model:*` tags, resolve renamed/case-normalized repository redirects,
   and fold derivatives into their base roots. Multiple
   base roots share a merged model's contribution. No guesswork from name matching.
3. Preliminary-rank roots using the same signals with the ecosystem visible in
   those feeds. Select 40 roots using the purpose-aware shortlist policy above
   (or the top 40 by popularity in popularity mode), and query up to 300 derivatives sorted by
   downloads **and** up to 300 sorted by creation date. Deduplicate the union and
   resolve additional ancestry. These scans are not restricted by the task filter.
4. Recompute the following signals across the shortlisted roots:

| Signal | Weight | Definition |
| --- | ---: | --- |
| Momentum | 35% | Maximum of base Hub `trendingScore` and 90% of the strongest observed descendant's score; merged descendants split credit. |
| Adoption | 20% | Base download-rate proxy plus relation-weighted descendant proxies. Each proxy is `downloads / max(1, min(repo_age_days, 30))`. |
| Likes | 10% | Base cumulative likes plus 25% of observed descendant likes. |
| Recency | 15% | `2 ** (-age_days / 30)`, using the earliest observed same-publisher repo in the lineage. Missing dates get zero recency. |
| Ecosystem | 20% | Sum of square roots of weighted recent derivative contributions per external publisher. |

For the ecosystem signal, only repositories created within the last 30 days count
(`--window-days` changes this). Contributions decay with a 30-day half-life.
Quantizations receive 0.35 credit, adapters 0.8, merges 0.5, fine-tunes 1.0, and
unknown relationships 0.6. Repos with no observed likes, downloads, or trending score
receive only 0.1 of this ecosystem credit. Same-publisher derivatives do not count
toward external ecosystem adoption, but can contribute downloads, likes and trend.
Square roots reduce the advantage of one publisher mass-uploading variants.
Download adoption uses the same relation weights, regardless of publisher.

All signals except recency are transformed with `log1p` and divided by the largest
transformed value in the ranked cohort. The score is their weighted sum times 100.
It is relative to this run's candidate set, not an absolute quality or probability
measure. Recency is soft: old models can still rank if current momentum is strong.
The weights and raw/normalized components are saved in every JSON report.

## Interpretation and limitations

- These are **exact base checkpoints**, not inferred product families. Distinct
  sizes can appear separately, but their fine-tunes and quantizations do not occupy
  extra top-N slots. A popular official quantized release may therefore be listed
  under its BF16 base ID; JSON also identifies its strongest official representative.
- `downloads` is the Hub's **rolling last-30-day request counter**, not all-time
  downloads or unique users. `GET` and `HEAD` requests can count. GGUF repositories
  can count multiple files. The table's raw family sum is informational; scoring
  discounts quantizations. No public daily series is fabricated.
- Likes are cumulative. The rate proxy is an average over a window, **not** a
  measurement of download acceleration or downloads specifically today.
- Repo creation dates approximate first availability, **not verified release
  dates**; a repo can be created before the weights are released. `lastModified`
  is intentionally not used as a release date. A later edit does not make an old
  checkpoint "new".
- Derivative counts and publisher counts are **observed lower bounds**. Targeted
  scans find explicitly tagged children; transitive descendants also count when
  encountered in discovery/scans and their lineage can be resolved. The script
  does not exhaustively crawl every descendant or infer undocumented ancestry.
- A capped/failed scan is flagged in JSON and with `+` beside the observed count.
  Missing metadata, unavailable ancestors, and failed secondary feeds are reported
  rather than invented. Failure of the primary trending feed aborts the report.
- Candidate discovery and preliminary shortlisting are bounded. Increasing limits
  improves recall but costs more API calls. Cache hits, limited concurrency,
  pagination, and retries for rate limits/transient failures keep normal runs cheap.
- No news, benchmark quality, proprietary-only model APIs, or independent release
  verification is included. Popularity can be gamed; scores do not claim otherwise.

## Primary API references

- Hugging Face `ModelInfo` / `list_models`: `https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api`
- Download counter semantics: `https://huggingface.co/docs/hub/models-download-stats`
- Model-card metadata: `https://huggingface.co/docs/hub/model-cards`
- Public discovery API: `https://huggingface.co/api/models?sort=trendingScore&direction=-1`

The implementation uses `httpx` against that public API, with compact `expand[]`
fields, exact `base_model:ORG/MODEL` filters, and the server's pagination links.
