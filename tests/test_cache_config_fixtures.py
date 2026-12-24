# Copyright 2026 The Torch-Spyre Authors.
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

"""Every Hub fixture the tests download must be declared in the cache config, pinned.

A fixture missing from that config is never warmed into the shared ``HF_HOME``,
and an unpinned one is orphaned as soon as a later warm-up advances the cached
``refs/main``. Both surface only on the offline Spyre runner, as a bare
``LocalEntryNotFoundError`` far from the cause, so assert them here instead.

Imports stay free of torch (like the sibling coverage tests) so this runs on the
bare CPU lane, which installs only pytest and PyYAML and passes --noconftest.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests._hub_fixtures import (
    CACHE_CONFIG_DIR,
    dataset_revision,
    declared_dataset_files,
    declared_dataset_revisions,
    fixtures_in_use,
    is_pinned_revision,
)

SHIPPED_CONFIG = CACHE_CONFIG_DIR / "hf_models_and_datasets.yaml"


def _write_config(path: Path, revision: object) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "models": [],
                "datasets": [
                    {
                        "repo_id": "org/dataset",
                        "revision": revision,
                        "files": ["clip.wav"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_every_fixture_in_use_is_cache_warmed() -> None:
    """A fixture the helpers download but the cache job never warms fails offline CI."""
    declared = {(f.repo_id, f.filename) for f in declared_dataset_files()}
    missing = fixtures_in_use() - declared
    assert not missing, (
        f"Add these to the datasets section of {SHIPPED_CONFIG.name}, under a "
        f"revision that contains them: {sorted(missing)}"
    )


def test_fixtures_in_use_resolve_a_pinned_revision() -> None:
    """``dataset_revision`` must answer, with a full SHA, for every repo in use."""
    for repo_id in sorted({repo_id for repo_id, _ in fixtures_in_use()}):
        assert is_pinned_revision(dataset_revision(repo_id))


def test_shipped_config_pins_every_declared_revision() -> None:
    """Branch names and short SHAs resolve differently for the job and the tests."""
    declared = declared_dataset_files()
    assert declared, f"{SHIPPED_CONFIG.name} declares no dataset fixtures"
    for fixture in declared:
        assert is_pinned_revision(fixture.revision), (
            f"{fixture.repo_id} must pin a full 40-character commit SHA, "
            f"got {fixture.revision!r}"
        )


def test_declared_files_are_unique() -> None:
    """A duplicated entry downloads the same file twice and can mask a typo."""
    declared = [(f.repo_id, f.filename) for f in declared_dataset_files()]
    duplicates = sorted({entry for entry in declared if declared.count(entry) > 1})
    assert (
        not duplicates
    ), f"Listed more than once in {SHIPPED_CONFIG.name}: {duplicates}"


@pytest.mark.parametrize(
    "revision",
    ["main", "refs/pr/1", "815cc10a", "815cc10a370ee7ee16c3e399214da0a23a5aeb1", None],
    ids=["branch", "ref", "short-sha", "39-chars", "missing"],
)
def test_unpinned_revision_is_rejected(revision: object, tmp_path: Path) -> None:
    """The parser refuses anything but a full SHA, so a floating pin cannot merge."""
    config = _write_config(tmp_path / "cache.yaml", revision)
    with pytest.raises(ValueError, match="40-character commit SHA"):
        declared_dataset_files(config)


def test_conflicting_revisions_for_one_repo_are_rejected(tmp_path: Path) -> None:
    """Two pins for one repo would warm one snapshot and read another."""
    sha_a = "0" * 40
    sha_b = "1" * 40
    config = tmp_path / "cache.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "models": [],
                "datasets": [
                    {"repo_id": "org/dataset", "revision": sha_a, "files": ["a.wav"]},
                    {"repo_id": "org/dataset", "revision": sha_b, "files": ["b.wav"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting"):
        declared_dataset_revisions(config)
