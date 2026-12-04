"""Dataset entries in the cache config: optional revision pin."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

CACHE_CONFIG_DIR = Path(__file__).resolve().parent.parent / ".github" / "cache_config"
if str(CACHE_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CACHE_CONFIG_DIR))

import manage_cache  # noqa: E402

SHA = "cde32380abb74dc9db1eb046b27dab791e54463f"


def _config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cache.yaml"
    path.write_text(text)
    return path


def test_dataset_revision_is_optional_and_returned(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path,
        "datasets:\n"
        "  - repo_id: org/data\n    files: [a.jpeg]\n"
        f"  - repo_id: org/data\n    revision: {SHA}\n    files: [b.wav]\n",
    )
    assert manage_cache.cache_warmed_dataset_files(cfg) == [
        ("org/data", "a.jpeg", None),
        ("org/data", "b.wav", SHA),
    ]


@pytest.mark.parametrize("revision", ["main", SHA[:12], SHA.upper(), 123])
def test_dataset_revision_must_be_a_full_commit_sha(
    tmp_path: Path, revision: object
) -> None:
    # A branch name would move with the Hub and orphan files again.
    cfg = _config(
        tmp_path,
        f"datasets:\n  - repo_id: org/data\n    revision: {revision}\n    files: [b.wav]\n",
    )
    with pytest.raises(ValueError, match="40-hex commit SHA"):
        manage_cache.cache_warmed_dataset_files(cfg)


def test_cache_dataset_files_passes_revision_to_both_lookups() -> None:
    with patch.object(manage_cache, "hf_hub_download") as download:
        failures = manage_cache.cache_dataset_files(
            [("org/data", "a.jpeg", None), ("org/data", "b.wav", SHA)], token="t"
        )
    assert failures == []
    revisions = [c.kwargs["revision"] for c in download.call_args_list]
    assert revisions == [None, None, SHA, SHA]
    assert download.call_args_list[3].kwargs["local_files_only"] is True


def test_repo_config_parses() -> None:
    files = manage_cache.cache_warmed_dataset_files()
    assert (
        "huggingface/documentation-images",
        "pipeline-cat-chonk.jpeg",
        None,
    ) in files
