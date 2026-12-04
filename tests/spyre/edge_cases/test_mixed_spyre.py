# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spyre edge case: ``mixed_short`` (batch=3 mixed-length scheduling)."""

import pytest

from tests.model_registry import (
    CAUSAL_PATHS,
    NON_BLOCKING_CAUSAL_EDGE_MODELS,
    xfail_non_blocking,
)
from tests.spyre.edge_cases._shared import run_greedy_case

pytestmark = pytest.mark.model_harness("causal_edge")

# Same table as the --model-path override in tests/conftest.py, for plain runs.
EDGE_PATHS = xfail_non_blocking(CAUSAL_PATHS, table=NON_BLOCKING_CAUSAL_EDGE_MODELS)


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_mixed_short_spyre(model_path: str, trust_remote_code: bool | None) -> None:
    ok, detail = run_greedy_case(
        model_path, "mixed_short", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_mixed_with_single_token_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_greedy_case(
        model_path, "mixed_with_single_token", trust_remote_code=trust_remote_code
    )
    assert ok, detail
