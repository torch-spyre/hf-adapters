# Native reference results

Run `python -m evals.lm_eval.run_benchmarks --backend hf --write-references`
in a CUDA Transformers environment, then commit the generated model JSON files
here. See [the evaluation guide](../README.md) for setup and comparison rules.

No reference scores are fabricated or inferred from Spyre runs. Until a native
reference exists, CI reports the model's scores with `missing_reference`.

The December 6, 2026 CCC run covers all 20 nightly models on GSM8K, MMLU,
GPQA Diamond, AIME24, and IFEval. These are the configured regression samples,
not full leaderboard scores. All 100 results used Transformers 5.23.0 and
lm-eval 0.4.13. Each benchmark records its checkpoint SHA, effective settings,
sample hashes, and scoring-package versions. Granite 4.2-30B and LFM2.5-2.6B
also retain the evidence used to verify their checkpoint from their job-private
Hub snapshots.

The current evaluator uses Transformers 5.26.0. It still uses these checkpoint
pins, but reports `incompatible_reference` for all 100 comparisons until native
GPU references are regenerated with the new version.
