# Native reference results

Run `python -m evals.lm_eval.run_benchmarks --backend hf --write-references`
in a CUDA Transformers environment, then commit the generated model JSON files
here. See [the evaluation guide](../README.md) for setup and comparison rules.

No reference scores are fabricated or inferred from Spyre runs. Until a native
reference exists, CI reports the model's scores with `missing_reference`.

The checked-in references used Transformers 5.15.0. With the project's 5.23.0
pin, CI reports `incompatible_reference` until those native runs are repeated
with `--write-references --overwrite-references`. Do not relabel the old scores.
