"""Unit tests for the weekly scan's failure classifier.

Run with ``pytest --noconftest``: ``weekly_sub_process`` keeps torch out of
module scope, so only ``pytest`` and ``huggingface_hub`` are needed.

The error strings are copied from real 2026-12-12 embedding-scan rows (#963).
"""

from __future__ import annotations

import pytest

from tests.spyre.weekly_generation.failure_categories import (
    FAILURE_CATEGORY_CPU_LOAD_FAILED,
    FAILURE_CATEGORY_HARDWARE_EXCEPTION,
    FAILURE_CATEGORY_MISFORMED_HF_FAILED,
    FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION,
    FAILURE_CATEGORY_UNSUPPORTED_CHECKPOINT,
)
from tests.spyre.weekly_generation.weekly_sub_process import _classify_failure

_POOLING_FRAME: str = (
    '  File ".../sentence_transformers/sentence_transformer/modules/pooling.py",'
    " line 65, in wrapper\n    return func(*args, **kwargs)\n"
)


@pytest.mark.parametrize(
    "err",
    [
        # modules.json names 1_Pooling, but the repo has no 1_Pooling/config.json.
        "TypeError: Pooling.__init__() missing 1 required positional argument: "
        "'embedding_dimension'\n" + _POOLING_FRAME,
        # A sentence-transformers fork's pooling-config key.
        "TypeError: Pooling.__init__() got an unexpected keyword argument "
        "'output_key'\n" + _POOLING_FRAME,
        # A whole model config.json uploaded into 1_Pooling/.
        "TypeError: Pooling.__init__() got an unexpected keyword argument "
        "'_name_or_path'\n" + _POOLING_FRAME,
    ],
)
def test_malformed_pooling_config_is_misformed_checkpoint(err: str) -> None:
    assert (
        _classify_failure(err, FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION)
        == FAILURE_CATEGORY_MISFORMED_HF_FAILED
    )


@pytest.mark.parametrize(
    "module_class",
    ["pylate.models.Dense.Dense", "custom_st.DeweyTransformer"],
)
def test_third_party_st_module_is_unsupported_checkpoint(module_class: str) -> None:
    err: str = (
        f"ValueError: The model org/model references the module class "
        f"'{module_class}', which is not part of Sentence Transformers. Importing it "
        "executes third-party code. You can inspect the repository content at "
        "https://hf.co/org/model. Please pass the argument `trust_remote_code=True` "
        "to allow custom code to be run.\n"
    )
    assert (
        _classify_failure(err, FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION)
        == FAILURE_CATEGORY_UNSUPPORTED_CHECKPOINT
    )


@pytest.mark.parametrize(
    "default",
    [FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION, FAILURE_CATEGORY_CPU_LOAD_FAILED],
)
def test_unrecognised_error_keeps_default(default: str) -> None:
    err: str = "RuntimeError: shape mismatch in compiled block\n"
    assert _classify_failure(err, default) == default


def test_hardware_exception_still_wins() -> None:
    err: str = (
        "RuntimeError: Failed to open the IBM Spyre VFIO device\n"
        "TypeError: Pooling.__init__() missing 1 required positional argument\n"
    )
    assert (
        _classify_failure(err, FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION)
        == FAILURE_CATEGORY_HARDWARE_EXCEPTION
    )
