# /// script
# dependencies = [
#   "huggingface-hub",
#   "pyyaml",
# ]
# ///

# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple

import yaml

# huggingface_hub is imported where it is used, so the config-parsing helpers
# below stay importable from the bare CPU test lane, which installs only PyYAML.

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REGISTRY_PATH = REPO_ROOT / "tests" / "model_registry.py"
DEFAULT_CACHE_CONFIG_PATH = (
    Path(__file__).resolve().parent / "hf_models_and_datasets.yaml"
)
EXCLUDE_FILE_PATH = REPO_ROOT / "tests" / "model_lists" / "exclude.yaml"
# No test loads pickles or non-PyTorch formats. For legacy ids such as "gpt2" the
# Hub's xet-read-token endpoint returns 404, so those files cannot be fetched.
WEIGHT_IGNORE_PATTERNS = [
    "*.pt",
    "*.bin",
    "*.onnx",
    "*.onnx_data",
    "*.tflite",
    "*.msgpack",
    "*.h5",
    "*.ot",
]
# Matches every `"path": "org/repo"` entry across the registry's model dicts.
_PATH_ENTRY_RE = re.compile(r'"path":\s*"([^"]+)"')
COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}")


class DatasetFile(NamedTuple):
    """One dataset fixture to warm, pinned to an exact commit."""

    repo_id: str
    filename: str
    revision: str


def _load_excluded_paths() -> frozenset[str]:
    """Load globally excluded model paths ('models' section) from tests/model_lists/exclude.yaml.

    This script only runs on the x86 CI/CD cluster, so arch-specific sections
    (e.g. 'ppc64le_models') are intentionally ignored here.
    """
    if not EXCLUDE_FILE_PATH.is_file():
        raise FileNotFoundError(f"Missing exclusions file: {EXCLUDE_FILE_PATH}")
    with open(EXCLUDE_FILE_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{EXCLUDE_FILE_PATH} did not parse to a mapping")

    if "models" in data:
        val = data["models"]
        if not (isinstance(val, list) and all(isinstance(x, str) for x in val)):
            raise ValueError(
                f"{EXCLUDE_FILE_PATH} 'models' section must be a list of strings (got {type(val).__name__})"
            )
    return frozenset(data.get("models") or [])


def _registry_model_paths(
    excluded: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Every HF repo referenced by tests/model_registry.py, minus globally excluded models."""
    text = MODEL_REGISTRY_PATH.read_text(encoding="utf-8")
    paths = set(_PATH_ENTRY_RE.findall(text))
    excluded_set = set(_load_excluded_paths()) if excluded is None else set(excluded)
    return sorted(paths - excluded_set)


def _read_config(config_file: str | Path) -> dict[str, Any]:
    with open(config_file, encoding="utf-8") as f:
        config: Any = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError("Cache configuration must be a mapping")
    return config


def _config_extra_models(config_file: str | Path) -> list[str]:
    models: Any = _read_config(config_file).get("models", []) or []
    if not isinstance(models, list) or any(
        not isinstance(model, str) or not model for model in models
    ):
        raise ValueError("models must be a list of non-empty repository IDs")
    return models


def build_download_list(extra_models: list[str] | None = None) -> list[str]:
    """Assemble and return the final filtered list of models to download."""
    excluded = set(_load_excluded_paths())
    extra = set(extra_models or [])
    return sorted((set(_registry_model_paths(excluded=excluded)) | extra) - excluded)


def cache_warmed_model_paths(
    config_file: str | Path = DEFAULT_CACHE_CONFIG_PATH,
) -> list[str]:
    """Every repo this job keeps warm; weekly_test.py never deletes their weights."""
    extra_models = _config_extra_models(config_file)
    return build_download_list(extra_models=extra_models)


def cache_warmed_dataset_files(
    config_file: str | Path = DEFAULT_CACHE_CONFIG_PATH,
) -> list[DatasetFile]:
    """Exact dataset fixtures needed by offline tests, each pinned to a commit.

    ``revision`` is mandatory: downloading at a branch name rewrites the cache's
    ``refs/<branch>`` to the newest upstream commit, so offline readers then look
    for every file under that commit's snapshot and miss any file this job did
    not fetch at that exact commit.
    """
    datasets: Any = _read_config(config_file).get("datasets", []) or []
    if not isinstance(datasets, list):
        raise ValueError("datasets must be a list of repositories with files")
    result: list[DatasetFile] = []
    for dataset in datasets:
        if not isinstance(dataset, dict):
            raise ValueError("Each dataset must declare repo_id, revision and files")
        repo_id: Any = dataset.get("repo_id")
        revision: Any = dataset.get("revision")
        filenames: Any = dataset.get("files")
        if not isinstance(repo_id, str) or not repo_id:
            raise ValueError("Each dataset must have a non-empty repo_id")
        if not isinstance(revision, str) or not COMMIT_SHA_RE.fullmatch(revision):
            raise ValueError(
                f"Dataset {repo_id}: revision must be a full 40-character commit "
                "SHA, so the cache job and the tests resolve the same snapshot"
            )
        if not isinstance(filenames, list) or not filenames:
            raise ValueError(f"Dataset {repo_id}: files must be a non-empty list")
        for filename in filenames:
            if not isinstance(filename, str) or not filename:
                raise ValueError(
                    f"Dataset {repo_id}: filenames must be non-empty strings"
                )
            result.append(DatasetFile(repo_id, filename, revision))
    return result


def dataset_revisions(
    config_file: str | Path = DEFAULT_CACHE_CONFIG_PATH,
) -> dict[str, str]:
    """The pinned revision per dataset repo, for tests to pass to ``hf_hub_download``."""
    revisions: dict[str, str] = {}
    for fixture in cache_warmed_dataset_files(config_file):
        pinned = revisions.setdefault(fixture.repo_id, fixture.revision)
        if pinned != fixture.revision:
            raise ValueError(
                f"Dataset {fixture.repo_id}: declared twice with conflicting "
                f"revisions {pinned} and {fixture.revision}"
            )
    return revisions


def cache_dataset_files(
    dataset_files: list[DatasetFile],
    *,
    token: str | None,
    force_download: bool = False,
) -> list[str]:
    """Download named files into HF_HOME and verify cache-only resolution.

    Return failed artifact names so the caller can finish other downloads and
    fail the job. Use the pinned revision, matching the tests' Hub lookups.
    """
    from huggingface_hub import hf_hub_download

    failures: list[str] = []
    for repo_id, filename, revision in dataset_files:
        artifact = f"dataset:{repo_id}/{filename}@{revision[:12]}"
        print(f"\n🚀 Processing: {artifact}...")
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                token=token,
                force_download=force_download,
            )
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                token=token,
                local_files_only=True,
            )
            print(f"✅ Success: {artifact} available offline!")
        except Exception as e:
            print(f"❌ Failed to cache {artifact}: {e}")
            failures.append(artifact)
    return failures


def main() -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    # Only these inaccessible repos may skip without failing the job (#863
    # review): a new typo, rename or lost gated access must stay a failure so
    # offline CI does not hit a cache miss later. Override without a code
    # change via comma-separated EXPECTED_GATED_REPOS / EXPECTED_MISSING_REPOS.
    expected_gated = os.getenv(
        "EXPECTED_GATED_REPOS",
        "google/gemma-3-1b-it,google/embeddinggemma-300m,bharatgenai/Param-1-5B",
    )
    expected_missing = os.getenv(
        "EXPECTED_MISSING_REPOS", "deepseek-ai/dspark_granite_4_1_8b_block7"
    )
    gated_allow = {r.strip() for r in expected_gated.split(",") if r.strip()}
    missing_allow = {r.strip() for r in expected_missing.split(",") if r.strip()}

    token = os.getenv("HF_TOKEN")
    force = os.getenv("FORCE_DOWNLOAD") == "true"
    config_file = Path(os.getenv("CACHE_CONFIG_FILE_PATH") or DEFAULT_CACHE_CONFIG_PATH)
    if not token:
        print("❌ Error: HF_TOKEN secret is not available or empty.")
        sys.exit(1)
    print("the HF_TOKEN is non-empty, length:", len(token))
    if not os.path.exists(config_file):
        print(f"❌ Error: Configuration file '{config_file}' not found.")
        sys.exit(1)
    try:
        models = cache_warmed_model_paths(config_file)
        dataset_files = cache_warmed_dataset_files(config_file)
    except Exception as e:
        print(f"❌ Error parsing {config_file}: {e}")
        sys.exit(1)
    if not models and not dataset_files:
        print(f"⚠️ Warning: No artifacts found in the registry or {config_file}.")
        sys.exit(0)
    print(f"📋 Found {len(models)} model(s) to cache:", models)
    print(f"📋 Found {len(dataset_files)} dataset file(s) to cache:")
    for repo_id, filename, revision in dataset_files:
        print(f"  - {repo_id}/{filename}@{revision[:12]}")
    failed_artifacts = cache_dataset_files(
        dataset_files, token=token, force_download=force
    )
    # Gated repos the token has not accepted, and repos missing on the Hub (or
    # private), are reported but do not fail the job; any other error does.
    gated: list[str] = []
    missing: list[str] = []
    for repo_id in models:
        print(f"\n🚀 Processing: {repo_id}...")
        try:
            # snapshot_download automatically reads and uses the HF_HOME env var
            snapshot_download(
                repo_id=repo_id,
                token=token,
                force_download=force,
                ignore_patterns=WEIGHT_IGNORE_PATTERNS,
            )
            print(f"✅ Success: {repo_id} cache verified!")
        except GatedRepoError as e:
            print(f"⚠️ Gated, no access for this token: {repo_id}: {e}")
            if repo_id in gated_allow:
                gated.append(repo_id)
            else:
                failed_artifacts.append(repo_id)
        except RepositoryNotFoundError as e:
            print(f"⚠️ Repository missing or private on the Hub: {repo_id}: {e}")
            if repo_id in missing_allow:
                missing.append(repo_id)
            else:
                failed_artifacts.append(repo_id)
        except Exception as e:
            print(f"❌ Failed to download {repo_id}: {e}")
            failed_artifacts.append(repo_id)
    if gated:
        print(f"\n⚠️ Skipped, gated with no access ({len(gated)}): {gated}")
    if missing:
        print(f"⚠️ Skipped, missing on the Hub ({len(missing)}): {missing}")
    if failed_artifacts:
        print(
            f"\n❌ Pipeline completed with errors. Failed artifacts: {failed_artifacts}"
        )
        sys.exit(1)
    print("\n🎉 All other models and dataset files successfully processed and cached!")


if __name__ == "__main__":
    main()
