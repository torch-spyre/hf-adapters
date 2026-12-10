# Model Ranking

[Back to Model Radar](https://github.com/torch-spyre/hf-adapters/wiki/Model-Radar)

Model Radar ranks **exact Hugging Face base checkpoints**, not entire product families.
Explicitly related fine-tunes, adapters, quantizations and merges contribute to their
resolved base roots instead of occupying separate slots for those same roots.
Distinct base sizes can still appear separately. This is a popularity and ecosystem
adoption radar, **not a benchmark-quality leaderboard or a support guarantee**.

The default ranking has two stages:

1. Calculate a popularity score from five signals.
2. Order by purpose group first, then by popularity within each group.

## 1. Understand the ranking

### Why this metric instead of just Hugging Face Trending?

Hugging Face Trending is already useful when the question is **"Which repositories
are attracting attention on Hugging Face?"** Model Radar addresses a different
question: **"Which important base checkpoints should we monitor and investigate,
considering current momentum, adoption through their derivatives, recent ecosystem
activity and the model purposes we care about?"**

A repository-level list can include multiple quantizations, adapters and fine-tunes
of the same underlying checkpoint. Their popularity may also be spread across
different publishers rather than concentrated on the original repository. Radar
uses explicitly declared ancestry to consolidate those signals and isolate the
**exact base checkpoints** behind that activity. It does not merge unrelated
checkpoints merely because they share a product-family name or infer ancestry from
similar names.

| What Radar adds | Why it helps identify important base checkpoints |
| --- | --- |
| Explicit lineage consolidation | Related derivatives contribute to their resolved base roots instead of crowding the list with variants of the same checkpoint. |
| Family adoption and likes | Activity on fine-tunes, adapters and quantizations can strengthen a base checkpoint even when its own repository is less active. |
| Recent external ecosystem | Activity across publishers provides an additional view of recent derivative adoption; per-publisher square roots reduce mass-uploading advantages. |
| Purpose-first ordering | General assistants and coding/agentic models remain ahead of unrelated specialists according to the documented priorities. |

The weighted score combines those adoption signals with current momentum and
recency. An older checkpoint with substantial ongoing derivative adoption can
therefore remain important even if its current base-repository trend is weaker.
Conversely, if the only goal is to follow HF Trending, sorting by `trendingScore`
may be sufficient and is simpler.

**This is an adoption-priority heuristic, not a claim of universal superiority over
HF Trending.** The weights are subjective, signals can overlap, and ancestry and
ecosystem observations are bounded by the available metadata and scans. We have
not demonstrated that this composite score predicts future adoption or useful
integration choices better than a trend-only baseline. It does not measure model
quality or establish that a checkpoint is supported.

Lineage consolidation and purpose preferences are separate from the weighted
formula: both could also be retained in a trend-only ranking. The composite score
is useful when we deliberately want the broader base-checkpoint adoption question,
and its added value should be evaluated against that simpler baseline.

### Popularity formula

```text
Score = 35 × N(momentum)
      + 20 × N(adoption)
      + 10 × N(likes)
      + 15 × recency
      + 20 × N(ecosystem)
```

Each signal except recency is normalized separately against the **full final candidate
cohort**, not just the displayed top 20 or the two examples below:

```text
N(signal for model) = ln(1 + raw signal for model)
                   / max over candidates of ln(1 + their raw signal)
```

If the maximum is zero, that normalized signal is zero. Recency is already between
zero and one and is not log-normalized. Scores range from 0 to 100 and are relative
to that run's candidates; 80 is not an 80% quality or probability measurement.

For a descendant, `share = 1 / number of resolved base roots`. A multi-base merge
therefore splits its contribution. Let `weight` be its relationship discount:

| Relationship | Weight used for adoption and ecosystem |
| --- | ---: |
| Quantization | 0.35 |
| Adapter | 0.8 |
| Merge | 0.5 |
| Fine-tune | 1.0 |
| Unknown | 0.6 |

The raw signals are:

| Signal | Calculation |
| --- | --- |
| Momentum, 35 points maximum | `max(base trendingScore, max(0.9 × descendant trendingScore × share))`. This is a maximum, not a sum. Relationship weights do not discount momentum. |
| Adoption, 20 points maximum | `base download-rate proxy + sum(weight × share × descendant download-rate proxy)`. Each repository's proxy is `downloads_30d / max(1, min(repo_age_days, 30))`. Unknown ages use 30 days. |
| Likes, 10 points maximum | `base likes + sum(0.25 × share × descendant likes)`. Relationship weights do not discount likes. |
| Recency, 15 points maximum | `2 ** (-official_lineage_age_days / 30)`. Age starts at the earliest observed, non-future same-publisher repository in the lineage. Missing dates give zero recency. |
| Ecosystem, 20 points maximum | For each external publisher, sum its recent descendants' `weight × share × engagement × 2 ** (-descendant_age_days / 30)`; then sum the square roots of those publisher totals. |

For ecosystem, only descendants created within the last **30 days** count by default
(`--window-days` changes that inclusion window, not the 30-day decay half-life).
`engagement` is 1 if any likes, downloads or trending activity are observed, otherwise
0.1. Same-publisher descendants do not contribute to external ecosystem, but can
contribute to adoption, likes and momentum. Square roots reduce the advantage of
one publisher uploading many variants. Publisher names are case-insensitive.

### Purpose-first ordering

The default `--ranking-mode general-first` uses these strict priority groups:

| Tier | Group |
| ---: | --- |
| 0 | General-purpose generative models, including general multimodal assistants |
| 1 | Coding/software-engineering and agentic generative specialists |
| 2 | Other models, including embeddings, or insufficiently described models |
| 3 | Medical/healthcare, audio/speech/music, video, graphics/SVG, image-generation and specialized visual models |

Multimodal inputs alone do not demote a general-purpose assistant. The classification
uses the enriched purpose, model type, specialization, task and output modalities.
Purpose changes the **order, not the score**. A tier-3 specialist cannot outrank a
tier-0 assistant just by having a higher score.

Pure popularity order sorts by descending score, then descending family momentum,
then ascending model ID. Scores are rounded to four decimal places before sorting.
`popularity_rank` records that order. Final `rank` sorts by ascending tier, then
`popularity_rank`. `--ranking-mode popularity` skips the purpose preference.

### Which models are compared?

Discovery unions up to 200 repositories from each of four feeds: trending, 30-day
downloads, likes and creation date. Explicit ancestry is resolved before preliminary
scoring. By default, 40 roots are shortlisted; in general-first mode, 75% of the
shortlist is reserved for broad generative pipeline tags when enough are available.
Targeted scans then collect up to 300 derivatives per root sorted by downloads and
up to 300 sorted by creation date, deduplicate, resolve ancestry and recompute.
Purpose classification and final ordering follow enrichment. Scans are bounded;
observed ecosystem counts are lower bounds, not exhaustive HF model-tree counts.

## 2. Start with the data visible on Hugging Face

Here, **Qwen 4** means [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
and **Qwen 3.8** means [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
Other sizes or releases are separate checkpoints and can rank differently.

These are the public model-page values observed on **December 10, 2026, around
11:32–11:33 UTC**. Likes are shown in abbreviated form by the HF UI.

| Visible HF field | Qwen4-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Likes | 7.7k | 21.3k |
| Downloads last month / rolling 30 days | 214,555 | 4,217,370 |
| Sidebar model size | 57B params | 28B params |
| Model-tree adapters | 115 | 483 |
| Model-tree fine-tunes | 387 | 1,176 |
| Model-tree merges | 13 | 47 |
| Model-tree quantizations | 1,236 | 2,107 |

### Why Qwen 4 shows 57B instead of 35B

For this checkpoint, the difference is **not merely rounding or a quantization
artifact**. The [official Qwen 4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
explicitly lists:

> 35B with 3B activated, plus 20B n-gram embedding and 2B MTP

| Component shipped in the checkpoint | Approximate parameters |
| --- | ---: |
| Main MoE language model | 35B |
| Additional n-gram embeddings | 20B |
| Multi-token prediction (MTP) module | 2B |
| **Entire checkpoint, including the additional modules** | **57B** |

These numbers describe different scopes:

- **35B** is the main model's headline parameter count, used in the
  `Qwen4-35B-A3B` name and the Radar's publisher-based Size field.
- **3B active** describes the activated parameters per token within the main MoE
  model; it is not the entire checkpoint's stored parameter count.
- **Approximately 57B** includes the additional n-gram embeddings and MTP weights
  shipped with the main model. The snapshot records **56.8233B stored tensor
  elements**, which HF rounds to **57B params** in its sidebar.

In short: **35B core model; approximately 57B including n-gram embeddings and MTP**.
The extra roughly 22B parameters explain the large difference; ordinary rounding
only explains the final sidebar display of 56.8233B as 57B.

For Qwen 3.8, the run records a publisher size of 27B (Dense) and 27.7814B stored
tensor elements, displayed as 28B in the HF sidebar. Parameter counts, architecture
and these UI model-tree counts do **not** directly enter the popularity formula.

### Freeze the snapshot before doing arithmetic

Live counters change. To avoid mixing today's page values with earlier ecosystem
measurements, **all arithmetic below uses the successful
[workflow run 48526360602](https://github.com/torch-spyre/hf-adapters/actions/runs/48526360602)**:

- Data timestamp: **December 10, 2026, 10:34:33.353283 UTC**.
- Execution timestamp: **December 10, 2026, 10:34:37.902143 UTC**.
- Artifact: `model-radar-48526360602`, file `latest.json`.
- Final cohort: **40 base checkpoints**; displayed results: top **20**.
- Ranking mode: `general-first`; recent ecosystem window: 30 days.

The run's exact HF counters and additional API metadata are:

| Snapshot field | Qwen4-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Base likes | 7,679 | 21,299 |
| Base downloads, rolling 30 days | 185,717 | 4,257,099 |
| Base `trendingScore` | 6,323 | 115 |
| Earliest official repository creation, UTC | 2026-12-03 02:45:46 | 2026-08-05 08:22:59 |
| Official lineage age, days, before display rounding | 7.325548070405092 | 127.09136982966434 |
| Observed descendants | 634 | 607 |
| Observed descendants created within 30 days | 633 | 361 |
| Recent external publishers | 403 | 250 |
| Unweighted observed family downloads, 30 days | 52,584,977 | 68,374,507 |
| Relationship/share-weighted family downloads, 30 days | 20,817,872.225 | 27,915,499.925 |

Both targeted scans reached their 300-result caps for both sorts. Their unions
overlap and can also include descendants found during initial discovery, so the
634/607 totals are not simply 300 + 300. The live HF model-tree counts above are
not interchangeable with these bounded scan totals.

`trendingScore` and repository creation timestamps are HF API metadata; they are
not the headline likes/download counters. Family signals require descendant
metadata and cannot be inferred from the two base counters alone. Downloads are
rolling request counters, not all-time downloads or unique users; the daily proxy
is an age-adjusted average, not measured download acceleration.

## 3. Convert the snapshot into raw signals

### Example A: Qwen4-35B-A3B

**Momentum.** The base's 6,323 exceeds every discounted descendant contribution:

```text
momentum = max(6,323, all 0.9 × descendant trend × share) = 6,323
```

For example, the explicitly related quantization
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
has one resolved root, 3,095 likes, 19,657,794 downloads and a trend of 2,515 in
this snapshot. Its trend contribution is `0.9 × 2,515 = 2,263.5`, below the base.

**Adoption.** The base is only 7.325548 days old, so divide by that age rather than 30:

```text
base proxy = 185,717 / 7.325548070405092 = 25,351.959774
```

The Unsloth repository was created on December 3 at 04:11:31 UTC, so its own age
is 7.265999459294 days. Its adoption contribution is:

```text
0.35 × 19,657,794 / 7.265999459294 = 946,907.295898
other descendants' combined weighted proxies = 2,367,745.023015
adoption = 25,351.959774 + 946,907.295898 + 2,367,745.023015
         = 3,340,004.278687
```

Each descendant uses its **own** age denominator. Dividing the weighted family
downloads by the base age would give the wrong signal.

**Likes.** All descendants contribute at 25%, after ancestry sharing:

```text
Unsloth likes contribution = 0.25 × 3,095 = 773.75
all descendants' combined likes contribution = 5,283.916667
likes = 7,679 + 5,283.916667 = 12,962.916667
```

**Recency.** Use the unrounded official lineage age:

```text
recency = 2 ** (-7.325548070405092 / 30) = 0.844292652600
```

**Ecosystem.** Unsloth's example quantization is recent, external and engaged, so
its contribution to that publisher's total before the square root is:

```text
0.35 × 1 × 1 × 2 ** (-7.265999459294 / 30) = 0.295909279699
ecosystem = sum(sqrt(recent weighted contributions per external publisher))
          = 278.155323303130 across 403 observed publishers
```

If the same publisher has other qualifying descendants, add their contributions
**before** taking its one square root; do not take one square root per repository.

### Example B: Qwen3.8-27B

**Momentum.** A descendant provides more current momentum than the base.
[prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
has one resolved root, 1,567 likes, 1,273,367 downloads and a trend of 156:

```text
momentum = max(115, 0.9 × 156, other descendants' contributions) = 140.4
```

**Adoption.** The base is older than 30 days, so its denominator is capped at 30.
The Prism repository was created on November 24 at 16:32:20 UTC; its own age is
15.751543440775 days, so its denominator is smaller:

```text
base proxy = 4,257,099 / 30 = 141,903.3
Prism contribution = 0.35 × 1,273,367 / 15.751543440775 = 28,294.271712
other descendants' combined weighted proxies = 809,988.044433
adoption = 141,903.3 + 28,294.271712 + 809,988.044433 = 980,185.616145
```

**Likes.**

```text
Prism likes contribution = 0.25 × 1,567 = 391.75
all descendants' combined likes contribution = 13,644.275
likes = 21,299 + 13,644.275 = 34,943.275
```

**Recency.**

```text
recency = 2 ** (-127.09136982966434 / 30) = 0.053054576196
```

**Ecosystem.** The Prism quantization is recent, external and engaged:

```text
Prism credit before its publisher's square root
    = 0.35 × 1 × 1 × 2 ** (-15.751543440775 / 30) = 0.243227014586
ecosystem = sum(sqrt(recent weighted contributions per external publisher))
          = 182.732407557306 across 250 observed publishers
```

**Aggregation evidence:** `latest.json` saves the full raw signal totals and ten
illustrative descendants per root, not every descendant's metadata or every
publisher subtotal. The "other descendants" and final ecosystem totals above are
recorded aggregates, not quantities independently reconstructed from those ten
examples. The examples show how individual contributions are calculated. The
normalization, score and ranking below are fully reproducible from the saved
cohort's raw signals without new HF requests.

## 4. Normalize against the full cohort

The maximum raw value for each normalized signal in this 40-model snapshot is:

| Signal | Cohort maximum | Model supplying the maximum | `ln(1 + maximum)` |
| --- | ---: | --- | ---: |
| Momentum | 6,323 | Qwen4-35B-A3B | 8.752107198329 |
| Adoption | 3,340,004.2786866184 | Qwen4-35B-A3B | 15.021482945397 |
| Likes | 34,943.275 | Qwen3.8-27B | 10.461509928808 |
| Ecosystem | 278.1553233031301 | Qwen4-35B-A3B | 5.631768341262 |

Substitute each model's raw values into the formula. For example:

```text
Qwen 4 likes:
ln(1 + 12,962.916666666666) / ln(1 + 34,943.275) = 0.905215901015

Qwen 3.8 momentum:
ln(1 + 140.4) / ln(1 + 6,323) = 0.565760066834

Qwen 3.8 adoption:
ln(1 + 980,185.616144714) / ln(1 + 3,340,004.2786866184) = 0.918384576763

Qwen 3.8 ecosystem:
ln(1 + 182.7324075573056) / ln(1 + 278.1553233031301) = 0.925727067665
```

Qwen 4 gets 1 for momentum, adoption and ecosystem because it sets those maxima.
Qwen 3.8 gets 1 for likes. Recency stays unchanged for both models.

## 5. Calculate the scores

| Signal | Maximum points | Qwen 4 normalized input | Qwen 4 points | Qwen 3.8 normalized input | Qwen 3.8 points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Momentum | 35 | 1.000000000000 | 35.000000000000 | 0.565760066834 | 19.801602339179 |
| Adoption | 20 | 1.000000000000 | 20.000000000000 | 0.918384576763 | 18.367691535253 |
| Likes | 10 | 0.905215901015 | 9.052159010150 | 1.000000000000 | 10.000000000000 |
| Recency | 15 | 0.844292652600 | 12.664389788995 | 0.053054576196 | 0.795818642943 |
| Ecosystem | 20 | 1.000000000000 | 20.000000000000 | 0.925727067665 | 18.514541353300 |

```text
Qwen 4:
35 + 20 + 9.052159010150 + 12.664389788995 + 20
    = 96.716548799145 → score 96.7165 → displayed 96.7

Qwen 3.8:
19.801602339179 + 18.367691535253 + 10 + 0.795818642943 + 18.514541353300
    = 67.479653870675 → score 67.4797 → displayed 67.5
```

The implementation sums **unrounded** contributions, then rounds the total to four
decimals. Each saved `score_breakdown` contribution is rounded separately. Adding
only those rounded contributions can differ from the saved total by 0.0001.

Qwen 3.8 has more base likes and base downloads, but Qwen 4 wins on current
momentum, age-adjusted family adoption, recency and recent external ecosystem.
Likes alone account for at most 10 points; base downloads alone are not adoption.

## 6. Turn the scores into ranks

First sort the **entire** cohort by popularity. Its first six models are:

| Popularity rank | Model | Score | Purpose group | Final rank |
| ---: | --- | ---: | --- | ---: |
| 1 | Qwen/Qwen4-35B-A3B | 96.7165 | General-purpose | **1** |
| 2 | thinkingmachines/Inkling-2-Mini | 77.4954 | General-purpose | 2 |
| 3 | CohereLabs/cohere-transcribe-2.0 | 69.6228 | Deprioritized specialist | 29 |
| 4 | baidu/Unlimited-SVG | 68.4440 | Deprioritized specialist | 30 |
| 5 | Qwen/Qwen3.8-27B | 67.4797 | General-purpose | **3** |
| 6 | openbmb/MiniCPM5-15B-A2.5B | 66.9820 | General-purpose | 4 |

Both Qwen checkpoints are tier 0, general-purpose multimodal generative models:

- **Qwen 4:** highest popularity score in the entire cohort, so popularity rank
  **1** and final rank **1**.
- **Qwen 3.8:** popularity rank **5**, but the speech and SVG specialists ahead of
  it move to tier 3. Only Qwen 4 and Inkling-2-Mini precede it in tier 0, so final
  rank **3**.

This explains why the visible table is not necessarily in descending score order
across purpose groups. With `--ranking-mode popularity`, Qwen 3.8 would remain
rank **5** in this same snapshot.

## 7. Reproduce the downstream calculation

While the artifact is available, download it and recompute from its saved raw
signals using the utility. Run from `utils/hot_models` after `uv sync`:

```sh
gh run download 48526360602 --repo torch-spyre/hf-adapters \
  --name model-radar-48526360602 --dir /tmp/model-ranking-example

uv run python - <<'PY'
import json
from pathlib import Path

from hot_models import apply_preferences, rank_rows

report = json.loads(Path("/tmp/model-ranking-example/latest.json").read_text())
expected = {
    row["model_id"]: (row["score"], row["popularity_rank"], row["rank"])
    for row in report["all_ranked_models"]
}
rank_rows(report["all_ranked_models"])
apply_preferences(report, report["parameters"]["ranking_mode"])
for row in report["all_ranked_models"]:
    actual = (row["score"], row["popularity_rank"], row["rank"])
    assert actual == expected[row["model_id"]]
    if row["model_id"] in {"Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-27B"}:
        print(row["model_id"], actual)
PY
```

Expected output: Qwen 4 `(96.7165, 1, 1)`; Qwen 3.8 `(67.4797, 5, 3)`.
Artifacts are retained for 30 days. The numeric tables on this page preserve the
worked example after expiration. Later workflow runs can change counters, ages,
cohort maxima, classifications and ranks; they do not rewrite this dated example.

## Sources and maintenance

- [Snapshot workflow run and artifact](https://github.com/torch-spyre/hf-adapters/actions/runs/48526360602).
- [Qwen 4 model page](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen 3.8 model page](https://huggingface.co/Qwen/Qwen3.8-27B).
- [Hugging Face model metadata API](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api).
- [Hugging Face download-counter semantics](https://huggingface.co/docs/hub/models-download-stats).
- [Implementation and guide source](https://github.com/torch-spyre/hf-adapters/tree/add-hot-models-utility/utils/hot_models): `root_rows`, `rank_rows`, `preference_group` and `apply_preferences` in `hot_models.py`; link rendering and publication in `wiki_publish.py`.

`Model-Ranking.md` is maintained beside the utility. Each normal execution publishes
it together with the generated Model Radar page in one wiki commit. The generated
Radar always includes a visible link back here, so refreshing it does not remove
the explanation. `--no-publish` leaves both wiki pages unchanged.
