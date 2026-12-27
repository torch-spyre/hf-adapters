#!/usr/bin/env python3
"""
Generate dynamic test matrices for GitHub Actions workflows.

This script reads the model registry and generates JSON matrices for different
test suites. It supports manual exclusions and an allowlist filter passed as
command-line arguments.

Usage:
    python generate_test_matrix.py [--exclude MODEL_PATH ...] [--only MODEL_PATH ...] [--strict-perf] [--test-type TIER]

Example:
    python generate_test_matrix.py --exclude granite-vision phi4
    python generate_test_matrix.py --only Qwen/Qwen3-0.6B ministral/Ministral-3B-Instruct
"""

import argparse
import json
import sys
from pathlib import Path

# Add the project root to the Python path so we can import from tests/
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import tests.model_registry  # noqa: E402


def generate_matrices(
    exclude_models: list[str] | None = None,
    only_models: list[str] | None = None,
    strict_perf: bool = False,
    integration: bool = False,
    full_multicard_smoke: bool = False,
) -> dict[str, list[str]]:
    """
    Generate test matrices from the model registry.

    Args:
        exclude_models: List of model paths to exclude from all matrices
        only_models: If non-empty, restrict all matrices to just these model
            paths (applied after exclusions). Empty/None = no restriction.
        full_multicard_smoke: Use every eligible causal-LM checkpoint for the
            two-card smoke test instead of the smaller regression selection.

    Returns:
        dict: Dictionary containing the per-suite and combined matrix lists
    """
    exclude_models = set(exclude_models or [])
    requested = list(dict.fromkeys(only_models or ()))
    only_models = set(requested)

    # Every category has a smallest-per-adapter representative list (default)
    # and an unreduced "every registered path" list (ALL_*_PATHS, used by
    # --only so a caller can target a non-representative checkpoint, e.g. a
    # larger model sharing an adapter with a smaller default). Adding a new
    # category later just means adding a row here.
    registry = tests.model_registry
    multicard_paths = (
        registry.ALL_CAUSAL_PATHS
        if full_multicard_smoke
        else registry.MULTICARD_SMOKE_PATHS
    )
    categories: dict[str, tuple[list[str], list[str]]] = {
        "causal": (registry.CAUSAL_PATHS, registry.ALL_CAUSAL_PATHS),
        "multicard_smoke": (multicard_paths, multicard_paths),
        "embed": (registry.EMBED_PATHS, registry.ALL_EMBED_PATHS),
        "vision": (registry.VISION_PATHS, registry.ALL_VISION_PATHS),
        "image_classification": (
            registry.IMAGE_CLASSIFICATION_PATHS,
            registry.ALL_IMAGE_CLASSIFICATION_PATHS,
        ),
        "object_detection": (
            registry.OBJECT_DETECTION_PATHS,
            registry.ALL_OBJECT_DETECTION_PATHS,
        ),
        # Consumed by the SentenceTransformers multimodal suite.
        "multimodal_embed": (
            registry.MULTIMODAL_EMBED_PATHS,
            registry.ALL_MULTIMODAL_EMBED_PATHS,
        ),
        "masked_lm": (registry.MASKED_LM_PATHS, registry.ALL_MASKED_LM_PATHS),
        "question_answering": (
            registry.QUESTION_ANSWERING_PATHS,
            registry.ALL_QUESTION_ANSWERING_PATHS,
        ),
        "reranker": (registry.RERANKER_PATHS, registry.ALL_RERANKER_PATHS),
        "seq_classification": (
            registry.SEQ_CLASSIFICATION_PATHS,
            registry.ALL_SEQ_CLASSIFICATION_PATHS,
        ),
        "token_classification": (
            registry.TOKEN_CLASSIFICATION_PATHS,
            registry.ALL_TOKEN_CLASSIFICATION_PATHS,
        ),
        "structured_decision": (
            registry.STRUCTURED_DECISION_PATHS,
            registry.ALL_STRUCTURED_DECISION_PATHS,
        ),
        "decision": (registry.DECISION_PATHS, registry.ALL_DECISION_PATHS),
        "time_series": (registry.TIME_SERIES_PATHS, registry.ALL_TIME_SERIES_PATHS),
        "ctc": (registry.CTC_PATHS, registry.ALL_CTC_PATHS),
        "transducer": (registry.TRANSDUCER_PATHS, registry.ALL_TRANSDUCER_PATHS),
    }

    if only_models:
        if full_multicard_smoke:
            non_causal = sorted(only_models - set(multicard_paths))
            if non_causal:
                raise ValueError(
                    "Full multicard smoke requires eligible causal-LM paths; "
                    f"unavailable: {', '.join(non_causal)}"
                )
        available_paths = {
            path for _, all_paths in categories.values() for path in all_paths
        }
        unavailable_paths = sorted(only_models - available_paths)
        if unavailable_paths:
            formatted_paths = "\n  - ".join(unavailable_paths)
            raise ValueError(
                "--only contains model paths that are not available for matrix "
                f"generation (unregistered or excluded):\n  - {formatted_paths}"
            )

    if integration:
        suites = registry.integration_models(requested)
        for category, suite in (("causal", "token_compare"), ("vision", "vlm")):
            registered = categories[category][1]
            models = [p for p in suites[suite] if p in registered]
            if not requested and (skipped := sorted(set(suites[suite]) - set(models))):
                # integration_models already validated these defaults globally.
                print(
                    f"{suite}: skipping models excluded on this architecture: {', '.join(skipped)}",
                    file=sys.stderr,
                )
            categories[category] = (models, models)

    paths = {}
    for name, (representative_paths, all_paths) in categories.items():
        source = all_paths if only_models else representative_paths
        selected = [p for p in source if p not in exclude_models]
        if only_models:
            selected = [p for p in selected if p in only_models]
        paths[name] = selected

    if integration:
        # CI skips empty suites, so check actual coverage after all exclusions.
        covered = set(paths["causal"]) | set(paths["vision"])
        missing = sorted(only_models - exclude_models - covered)
        if missing:
            raise ValueError(
                "integration selected neither token_compare nor vlm for these "
                f"--only paths: {', '.join(missing)}"
            )
        if not covered:
            raise ValueError(
                "integration selected no token_compare or vlm models after exclusions"
            )

    # Feeds spyre-load-tests' matrix: test_load_spyre.py's five model_path suites.
    combined_paths = (
        paths["causal"]
        + paths["embed"]
        + paths["masked_lm"]
        + paths["question_answering"]
        + paths["seq_classification"]
        + paths["token_classification"]
    )

    # Perf is generative-only: spyre-perf-suite's inference.py imports
    # AutoSpyreModelForCausalLM and measures prefill+decode, so a non-causal path has no
    # decode phase. Dropping one silently emptied perf_matrix -> legs skipped -> SUCCESS on
    # a non-gating cell. Only perf tiers pass strict_perf; other tiers want these paths.
    if strict_perf and only_models:
        unbenchmarkable = sorted(set(only_models) - set(paths["causal"]))
        if unbenchmarkable:
            formatted_paths = "\n  - ".join(unbenchmarkable)
            raise ValueError(
                "perf can only benchmark causal-LM paths (spyre-perf-suite measures "
                "prefill+decode); these are registered but not causal-LM:\n  - "
                f"{formatted_paths}"
            )
        if not paths["causal"]:
            raise ValueError(
                "perf resolved an empty model list; every leg would be skipped"
            )

    return {
        "causal": paths["causal"],
        "multicard_smoke": paths["multicard_smoke"],
        "embed": paths["embed"],
        "vision": paths["vision"],
        "image_classification": paths["image_classification"],
        "object_detection": paths["object_detection"],
        "multimodal_embed": paths["multimodal_embed"],
        "masked_lm": paths["masked_lm"],
        "question_answering": paths["question_answering"],
        "combined": combined_paths,
        "reranker": paths["reranker"],
        "seq_classification": paths["seq_classification"],
        "token_classification": paths["token_classification"],
        "structured_decision": paths["structured_decision"],
        "decision": paths["decision"],
        "time_series": paths["time_series"],
        "ctc": paths["ctc"],
        "transducer": paths["transducer"],
        # Perf only benchmarks an explicit list (tests/model_lists/perf.yaml), never the whole registry.
        "perf": paths["causal"] if only_models else [],
    }


def format_for_github_actions(matrices: dict[str, list[str]]) -> dict[str, str]:
    """
    Format matrices as GitHub Actions JSON output.

    Args:
        matrices: Dictionary with matrix lists

    Returns:
        dict: Dictionary with JSON-stringified matrices
    """
    return {
        "causal_matrix": json.dumps(matrices["causal"]),
        "multicard_smoke_matrix": json.dumps(matrices["multicard_smoke"]),
        "embed_matrix": json.dumps(matrices["embed"]),
        "vision_matrix": json.dumps(matrices["vision"]),
        "image_classification_matrix": json.dumps(matrices["image_classification"]),
        "object_detection_matrix": json.dumps(matrices["object_detection"]),
        "multimodal_embed_matrix": json.dumps(matrices["multimodal_embed"]),
        "masked_lm_matrix": json.dumps(matrices["masked_lm"]),
        "question_answering_matrix": json.dumps(matrices["question_answering"]),
        "combined_matrix": json.dumps(matrices["combined"]),
        "reranker_matrix": json.dumps(matrices["reranker"]),
        "seq_classification_matrix": json.dumps(matrices["seq_classification"]),
        "token_classification_matrix": json.dumps(matrices["token_classification"]),
        "structured_decision_matrix": json.dumps(matrices["structured_decision"]),
        "decision_matrix": json.dumps(matrices["decision"]),
        "time_series_matrix": json.dumps(matrices["time_series"]),
        "ctc_matrix": json.dumps(matrices["ctc"]),
        "transducer_matrix": json.dumps(matrices["transducer"]),
        "perf_matrix": json.dumps(matrices["perf"]),
    }


def write_github_output(outputs):
    """
    Write outputs to GitHub Actions output file.

    Args:
        outputs: Dictionary of output_name -> output_value
    """
    import os

    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        # Not running in GitHub Actions, print to stdout for debugging
        print("Not running in GitHub Actions. Output would be:")
        for key, value in outputs.items():
            print(f"{key}={value}")
        return

    with open(github_output, "a") as f:
        for key, value in outputs.items():
            # GitHub Actions multiline output format
            f.write(f"{key}={value}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dynamic test matrices for GitHub Actions"
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Model keys to exclude from all matrices (e.g., granite-vision phi4)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="If given, restrict all matrices to just these model paths "
        "(e.g., Qwen/Qwen3-0.6B ministral/Ministral-3B-Instruct)",
    )

    parser.add_argument(
        "--full-multicard-smoke",
        action="store_true",
        help="Run two-card smoke for all eligible causal-LM checkpoints (daily scope)",
    )
    parser.add_argument(
        "--strict-perf",
        action="store_true",
        help="Reject non-causal perf paths (also enabled by --test-type perf)",
    )

    parser.add_argument(
        "--test-type",
        help="CI tier (integration uses per-suite lists; perf requires causal models)",
    )

    args = parser.parse_args()

    # Generate matrices
    matrices = generate_matrices(
        exclude_models=args.exclude,
        only_models=args.only,
        strict_perf=args.strict_perf or args.test_type == "perf",
        integration=args.test_type == "integration",
        full_multicard_smoke=args.full_multicard_smoke,
    )

    # Print summary for workflow logs
    print("Generated test matrices:")
    print(
        f"  Causal models ({len(matrices['causal'])}): {', '.join(matrices['causal'])}"
    )
    print(
        f"  Multicard-smoke models ({len(matrices['multicard_smoke'])}): "
        f"{', '.join(matrices['multicard_smoke'])}"
    )
    print(
        f"  Embedding models ({len(matrices['embed'])}): {', '.join(matrices['embed'])}"
    )
    print(
        f"  Vision models ({len(matrices['vision'])}): {', '.join(matrices['vision'])}"
    )
    print(
        f"  Image-classification models ({len(matrices['image_classification'])}): "
        f"{', '.join(matrices['image_classification'])}"
    )
    print(
        f"  Object-detection models ({len(matrices['object_detection'])}): "
        f"{', '.join(matrices['object_detection'])}"
    )
    print(
        f"  Multimodal embedding models ({len(matrices['multimodal_embed'])}): {', '.join(matrices['multimodal_embed'])}"
    )
    print(
        f"  Masked-LM models ({len(matrices['masked_lm'])}): {', '.join(matrices['masked_lm'])}"
    )
    print(
        f"  Question-answering models ({len(matrices['question_answering'])}): "
        f"{', '.join(matrices['question_answering'])}"
    )
    print(
        f"  Combined ({len(matrices['combined'])}): {', '.join(matrices['combined'])}"
    )
    print(
        f"  Reranker models ({len(matrices['reranker'])}): {', '.join(matrices['reranker'])}"
    )
    print(
        f"  Seq-classification models ({len(matrices['seq_classification'])}): "
        f"{', '.join(matrices['seq_classification'])}"
    )
    print(
        f"  Token-classification models ({len(matrices['token_classification'])}): "
        f"{', '.join(matrices['token_classification'])}"
    )
    print(
        f"  Structured-decision models ({len(matrices['structured_decision'])}): "
        f"{', '.join(matrices['structured_decision'])}"
    )
    print(
        f"  Decision models ({len(matrices['decision'])}): "
        f"{', '.join(matrices['decision'])}"
    )
    print(
        f"  Time series models ({len(matrices['time_series'])}): "
        f"{', '.join(matrices['time_series'])}"
    )
    print(f"  CTC speech models ({len(matrices['ctc'])}): {', '.join(matrices['ctc'])}")
    print(
        f"  Transducer speech models ({len(matrices['transducer'])}): "
        f"{', '.join(matrices['transducer'])}"
    )
    print(f"  Perf models ({len(matrices['perf'])}): {', '.join(matrices['perf'])}")

    if args.exclude:
        print(f"\nExcluded models: {', '.join(args.exclude)}")
    if args.only:
        print(f"\nRestricted to models: {', '.join(args.only)}")

    # Format for GitHub Actions
    outputs = format_for_github_actions(matrices)

    # Write to GitHub Actions output
    write_github_output(outputs)

    print("\nMatrices written to GitHub Actions output.")


if __name__ == "__main__":
    main()
