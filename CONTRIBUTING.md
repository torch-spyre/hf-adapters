# Contributing to hf-adapters

Thank you for your interest in contributing to hf-adapters! There are many ways to
contribute, and we appreciate all contributions.

Please:

* Open an issue before large PRs
* Follow our code style and tests
* Sign off commits with `git commit -s`

# Code Quality

The PR needs to meet the following code quality standards:

* We adhere to Google Python style guide and Google C++ style guide.
* Pass all linter checks. Please use pre-commit to format your code. See [this link](https://pre-commit.com/#usage) if pre-commit is new to you.
* The code needs to be well-documented to ensure future contributors can easily understand the code.
* Include sufficient tests to ensure the project stays correct and robust. This includes both unit tests and integration tests.
* Please add documentation to docs/ if the PR modifies the user-facing behaviors of hf-adapters. It helps hf-adapters users understand and utilize the new features or changes.
* For installing in a dev environment, run `uv sync --group oot` (see CLAUDE.md)

# New Adapter Performance Coverage

Before a new causal-LM adapter supported by the performance harness is complete,
include a Spyre-verified representative checkpoint in weekly performance coverage.
Set `weekly_perf: True` in its `tests/model_registry.py` entry, then regenerate
`tests/model_lists/perf.yaml` and the derived benchmark definitions:

```bash
python -m tests.generate_perf_yaml
python scripts/generate_bench_definitions.py
```

Commit the registry entry, generated performance list, benchmark definition, and
benchmark selections together. Validate that they stay in sync:

```bash
python scripts/generate_bench_definitions.py --check
pytest --noconftest tests/test_perf_coverage.py tests/test_perf_matrix_is_causal_only.py
```
