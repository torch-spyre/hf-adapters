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

"""Skip a test before it downloads model weights that do not fit on the disk.

The Hub cache is often shared by every job on a CI node, so a download that
fills the disk also fails the other jobs on that node. Torch-free, so
``tests/test_disk_guard.py`` runs on the bare CPU lane.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

GIB = 1024**3
RESERVE_ENV = "HF_ADAPTERS_DISK_RESERVE_GB"
DEFAULT_RESERVE_GB = 20.0


def _weight_files(siblings) -> list:
    """The top-level weight files from_pretrained downloads: safetensors, else .bin."""
    import fnmatch

    top = [s for s in siblings if "/" not in s.rfilename]
    names = {s.rfilename for s in top}
    # transformers loads model.safetensors / its index-listed model-*-of-* shards;
    # a second copy (consolidated.safetensors, model.fp16.safetensors) is never downloaded.
    for stem in ("model", "pytorch_model"):
        for ext in (".safetensors", ".bin"):
            if f"{stem}{ext}" in names:
                return [s for s in top if s.rfilename == f"{stem}{ext}"]
            shards = [
                s for s in top if fnmatch.fnmatch(s.rfilename, f"{stem}-*-of-*{ext}")
            ]
            if shards:
                return shards
    return []


def _is_cached(model_path: str, filename: str) -> bool:
    """True when any local snapshot already links the file.

    try_to_load_from_cache(revision=sha) misses after any upstream commit: the
    new snapshot dir does not exist yet, but the weight blobs do, and
    from_pretrained only re-links them.
    """
    from huggingface_hub import constants

    repo_dir = Path(constants.HF_HUB_CACHE) / (
        "models--" + model_path.replace("/", "--")
    )
    return any(p.is_file() for p in (repo_dir / "snapshots").glob(f"*/{filename}"))


def missing_weight_bytes(model_path: str) -> int | None:
    """Bytes of the weights of ``model_path`` not yet in the Hub cache.

    None when the Hub cannot say (offline, a local path, or a lookup error).
    """
    from huggingface_hub import HfApi, constants

    if constants.HF_HUB_OFFLINE or Path(model_path).exists():
        return None
    try:  # a guard must never fail the test it guards
        info = HfApi().model_info(model_path, files_metadata=True)
        return sum(
            s.size or 0
            for s in _weight_files(info.siblings or [])
            if not _is_cached(model_path, s.rfilename)
        )
    except Exception:
        return None


def skip_if_disk_short(model_path: str) -> None:
    """Skip when the download would leave less than the reserve free on the cache disk."""
    need = missing_weight_bytes(model_path)
    if not need:
        return
    from huggingface_hub import constants

    cache = Path(constants.HF_HUB_CACHE)
    while not cache.exists() and cache != cache.parent:
        cache = cache.parent
    try:  # a guard must never fail the test it guards
        free = shutil.disk_usage(cache).free
    except OSError:
        return
    try:
        reserve = float(os.environ.get(RESERVE_ENV, "") or DEFAULT_RESERVE_GB) * GIB
    except ValueError:  # e.g. "20G": fall back rather than fail the guarded test
        reserve = DEFAULT_RESERVE_GB * GIB
    if free - need < reserve:
        pytest.skip(
            f"not enough disk to download {model_path}: needs {need / GIB:.1f} GiB, "
            f"{cache} has {free / GIB:.1f} GiB free, and {reserve / GIB:.0f} GiB "
            f"must stay free for other jobs ({RESERVE_ENV})"
        )
