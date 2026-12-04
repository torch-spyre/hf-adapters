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

"""Spyre edge case: ``short_block_minus_one`` (last fill step of first block)."""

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
def test_short_block_minus_one_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_greedy_case(
        model_path, "short_block_minus_one", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_short_cross_block_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_greedy_case(
        model_path, "short_cross_block", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_short_one_token_spyre(model_path: str, trust_remote_code: bool | None) -> None:
    ok, detail = run_greedy_case(
        model_path, "short_one_token", trust_remote_code=trust_remote_code
    )
    assert ok, detail


@pytest.mark.parametrize("model_path", EDGE_PATHS, ids=CAUSAL_PATHS)
@pytest.mark.slow
def test_short_two_blocks_plus_spyre(
    model_path: str, trust_remote_code: bool | None
) -> None:
    ok, detail = run_greedy_case(
        model_path, "short_two_blocks_plus", trust_remote_code=trust_remote_code
    )
    assert ok, detail
