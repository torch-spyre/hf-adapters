# Native reference results

Run `python -m evals.lm_eval.run_benchmarks --backend hf --write-references`
in a CUDA Transformers environment, then commit the generated model JSON files
here. See [the evaluation guide](../README.md) for setup and comparison rules.

No reference scores are fabricated or inferred from Spyre runs. Until a native
reference exists, CI reports the model's scores with `missing_reference`.

CCC H100 array `706725` refreshed GSM8K (50 questions) and IFEval (32 prompts)
for all 20 weekly models on December 17, 2026, using batch size 4 and evaluator
commit `3f6a9b1c`. Each file records the source of its unchanged MMLU and GPQA
Diamond results in `reused_references`. The current suite omits AIME24.

CCC job array `250096` generated the original roster's references on December 10, 2026
(UTC), using NVIDIA H100 GPUs and evaluator commit `30f8c7a2`. All 20 weekly
models completed GSM8K, MMLU, GPQA Diamond, AIME24, and IFEval with
Transformers 5.26.0, lm-eval 0.4.13, and datasets 5.1.0.

The run used the same checkpoint SHAs as the previous 5.23.0 baseline. Each
benchmark records its effective settings, sample hashes, and scoring-package
versions. The scores cover the configured regression samples, not full
leaderboards.

The weekly Llama entry now uses the ungated Unsloth mirror. CCC H100 job
`250388` measured all five benchmarks on its pinned revision
`a2856192dd7c25b842431f39c179a6c2c2f627d1` on December 16, 2026 with
evaluator commit `116d7762` and the same package versions. The Meta reference
remains under its original model ID.

The weekly roster uses `unsloth/gemma-2-9b-it` in place of Mistral-Small 3.2.
CCC H100 array `387041` evaluated the five benchmarks independently on
December 16, 2026, at checkpoint `fc7d4737cda11c3a19af2b722319e846670b4d89`
with evaluator commit `116d7762` and the same package versions.
The old Mistral-Small reference was removed: lm-eval replaced the checkpoint's
trained output head with its input embeddings after loading, and re-encoding
its chat template changed the control tokens. Its scores are not a valid GPU
baseline. The two Ministral 3 checkpoints are separate roster entries.
