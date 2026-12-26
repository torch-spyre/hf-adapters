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

"""
Test that all adapter files in hf_adapters/ are registered in model_registry.py.

This test ensures that every hf_*.py adapter file has at least one corresponding
entry in either CAUSAL_LM_MODELS or EMBEDDING_MODELS dictionaries.
"""

import ast
from pathlib import Path

from tests.model_registry import (
    _EXCLUDED_PATHS,
    CAUSAL_LM_MODELS,
    CAUSAL_PATHS,
    CTC_MODELS,
    DECISION_MODELS,
    DRAFTER_KINDS,
    DSPARK_PATHS,
    EMBEDDING_MODELS,
    MASKED_LM_MODELS,
    MULTIMODAL_EMBEDDING_MODELS,
    NON_BLOCKING_CAUSAL_MODELS,
    QUESTION_ANSWERING_MODELS,
    RERANKER_MODELS,
    SEQ_CLASSIFICATION_MODELS,
    STRUCTURED_DECISION_MODELS,
    TOKEN_CLASSIFICATION_MODELS,
    TRANSDUCER_MODELS,
    VISION_MODELS,
    XPRESS_PATHS,
)

# Kinds kept out of CAUSAL_PATHS: drafters have their own path lists, and
# diffusion entries their own harness (see tests/model_registry.py).
_NON_AR_CAUSAL_KINDS = (*DRAFTER_KINDS, "diffusion")


def test_always_test_causal_models_are_enabled_and_blocking():
    """Every ``always_test`` AR causal model must gate the default test matrix."""
    always_test_paths = {
        info["path"]
        for info in CAUSAL_LM_MODELS.values()
        if info.get("always_test", False)
        and info.get("kind") not in _NON_AR_CAUSAL_KINDS
    }

    assert always_test_paths <= set(CAUSAL_PATHS)
    assert always_test_paths.isdisjoint(NON_BLOCKING_CAUSAL_MODELS)


def test_always_test_drafters_are_in_drafter_matrix():
    """Every ``always_test`` drafter must be collected by its drafter suite."""
    always_test_drafters = {
        info["path"]
        for info in CAUSAL_LM_MODELS.values()
        if info.get("always_test", False) and info.get("kind") in DRAFTER_KINDS
    }

    # Arch-specific exclusions (e.g. ppc64le) legitimately drop entries.
    expected = always_test_drafters - _EXCLUDED_PATHS
    assert expected <= set(DSPARK_PATHS) | set(XPRESS_PATHS)


def get_adapter_files():
    """
    Collect all hf_*.py adapter files from the hf_adapters directory.

    Excludes hf_common.py which is a shared utilities module, not an adapter.

    Returns:
        set: Set of adapter filenames (e.g., {'hf_granite.py', 'hf_llama.py', ...})
    """
    # Get the hf_adapters directory path
    hf_adapters_dir = Path(__file__).parent.parent / "hf_adapters"

    # Collect architecture adapters and task-specific backend integrations.
    adapter_files = {
        file_path.name
        for file_path in hf_adapters_dir.glob("hf_*.py")
        if file_path.name != "hf_common.py"
    }
    adapter_files.add("laya_backend.py")
    return adapter_files


def get_registered_adapters() -> set[str]:
    """
    Extract all adapter filenames referenced in the model registries.

    Returns:
        set: Set of adapter filenames referenced in CAUSAL_LM_MODELS or EMBEDDING_MODELS
    """
    registered_adapters: set[str] = set()

    for model_info in MULTIMODAL_EMBEDDING_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from CAUSAL_LM_MODELS
    for model_info in CAUSAL_LM_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from EMBEDDING_MODELS
    for model_info in EMBEDDING_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from MASKED_LM_MODELS
    for model_info in MASKED_LM_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from QUESTION_ANSWERING_MODELS
    for model_info in QUESTION_ANSWERING_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from VISION_MODELS (vision towers + multimodal VLMs)
    for model_info in VISION_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from RERANKER_MODELS
    for model_info in RERANKER_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from SEQ_CLASSIFICATION_MODELS
    for model_info in SEQ_CLASSIFICATION_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from TOKEN_CLASSIFICATION_MODELS
    for model_info in TOKEN_CLASSIFICATION_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from CTC_MODELS
    for model_info in CTC_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from TRANSDUCER_MODELS
    for model_info in TRANSDUCER_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from STRUCTURED_DECISION_MODELS
    for model_info in STRUCTURED_DECISION_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    # Collect adapters from DECISION_MODELS
    for model_info in DECISION_MODELS.values():
        adapter = model_info.get("adapter")
        if adapter:
            registered_adapters.add(adapter)

    return registered_adapters


def test_all_adapters_are_registered():
    """
    Test that every adapter or backend file is registered in model_registry.py.

    This ensures that:
    1. All adapter files are discoverable
    2. Each adapter has at least one test model
    3. No orphaned adapters exist without test coverage
    """
    # Get all adapter files from the filesystem
    adapter_files = get_adapter_files()

    # Get all adapters referenced in the registries
    registered_adapters = get_registered_adapters()

    # Find adapters that exist as files but are not registered
    unregistered_adapters = adapter_files - registered_adapters

    # Assert that all adapter files are registered
    assert not unregistered_adapters, (
        f"The following adapter files exist in hf_adapters/ but are not registered "
        f"in CAUSAL_LM_MODELS or EMBEDDING_MODELS in tests/model_registry.py:\n"
        f"{sorted(unregistered_adapters)}\n\n"
        f"Please add at least one model entry for each adapter to ensure test coverage."
    )


def test_no_invalid_adapter_references():
    """
    Test that all adapter references in model_registry.py point to existing files.

    This is the inverse check: ensure no broken references exist in the registry.
    """
    # Get all adapter files from the filesystem
    adapter_files = get_adapter_files()

    # Get all adapters referenced in the registries
    registered_adapters = get_registered_adapters()

    # Find registered adapters that don't have corresponding files
    invalid_references = registered_adapters - adapter_files

    # Assert that all registered adapters have corresponding files
    assert not invalid_references, (
        f"The following adapters are referenced in model_registry.py but do not "
        f"exist as files in hf_adapters/:\n"
        f"{sorted(invalid_references)}\n\n"
        f"Please either create the adapter files or remove the invalid references."
    )


def test_vlm_adapters_implement_generation_hooks() -> None:
    """Ensure every VLM adapter implements the generic generation protocol."""
    required_functions = {"_prefill_forward", "_logits_from_embeds"}
    required_metadata = {
        "_GENERATION_INPUT_NAMES",
        "_GENERATION_TOKEN_ALIGNED_INPUTS",
    }
    adapter_files = {
        info["adapter"] for info in VISION_MODELS.values() if info.get("kind") == "vlm"
    }
    adapter_dir = Path(__file__).parent.parent / "hf_adapters"

    for adapter_file in adapter_files:
        tree = ast.parse((adapter_dir / adapter_file).read_text())
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        functions.update(
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "partial"
            for target in node.targets
            if isinstance(target, ast.Name)
        )
        metadata = {
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        metadata.update(
            node.target.id
            for node in tree.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        )
        missing = (required_functions - functions) | (required_metadata - metadata)
        assert not missing, (
            f"{adapter_file} is missing VLM generation protocol members "
            f"{sorted(missing)}"
        )


def test_standard_gqa_adapters_prepare_lm_head():
    """Every adapter using the shared causal forward must install its LM head."""
    adapter_dir = Path(__file__).parent.parent / "hf_adapters"
    valid_setup_calls = {"prepare_lm_head_for_spyre", "prepare_standard_gqa"}

    for adapter_path in adapter_dir.glob("hf_*.py"):
        tree = ast.parse(adapter_path.read_text())
        uses_standard_forward = any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_run_forward"
                for target in node.targets
            )
            and isinstance(node.value, ast.Name)
            and node.value.id == "standard_gqa_forward"
            for node in tree.body
        )
        if not uses_standard_forward:
            continue

        prepare = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "prepare_for_spyre"
            ),
            None,
        )
        assert prepare is not None, f"{adapter_path.name} has no prepare_for_spyre"
        calls = {
            node.func.id
            for node in ast.walk(prepare)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert calls & valid_setup_calls, (
            f"{adapter_path.name} uses standard_gqa_forward but prepare_for_spyre "
            "does not install the shared LM-head callable"
        )


def test_adapter_coverage_details():
    """
    Provide detailed information about adapter coverage for debugging.

    This test always passes but prints useful information about the coverage.
    """
    adapter_files = get_adapter_files()
    registered_adapters = get_registered_adapters()

    # Count how many models use each adapter
    adapter_usage = {}
    for model_info in (
        list(CAUSAL_LM_MODELS.values())
        + list(EMBEDDING_MODELS.values())
        + list(MASKED_LM_MODELS.values())
        + list(QUESTION_ANSWERING_MODELS.values())
        + list(VISION_MODELS.values())
        + list(RERANKER_MODELS.values())
        + list(SEQ_CLASSIFICATION_MODELS.values())
        + list(TOKEN_CLASSIFICATION_MODELS.values())
        + list(CTC_MODELS.values())
        + list(TRANSDUCER_MODELS.values())
        + list(STRUCTURED_DECISION_MODELS.values())
    ):
        adapter = model_info.get("adapter")
        if adapter:
            adapter_usage[adapter] = adapter_usage.get(adapter, 0) + 1

    print("\n" + "=" * 70)
    print("ADAPTER COVERAGE REPORT")
    print("=" * 70)
    print(f"\nTotal adapter files found: {len(adapter_files)}")
    print(f"Total adapters registered: {len(registered_adapters)}")
    print("\nAdapter usage breakdown:")
    for adapter in sorted(adapter_files):
        count = adapter_usage.get(adapter, 0)
        status = "✓" if count > 0 else "✗"
        print(f"  {status} {adapter}: {count} model(s)")
    print("=" * 70)


# Made with Bob
