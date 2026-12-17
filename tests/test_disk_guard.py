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

"""skip_if_disk_short: skip before a download that does not fit, run otherwise."""

import shutil
import sys
from types import SimpleNamespace

import pytest

from tests import _disk_guard
from tests._disk_guard import GIB, skip_if_disk_short

MODEL = "org/big-model"
FILES = {
    "model-00001-of-00002.safetensors": 30 * GIB,
    "model-00002-of-00002.safetensors": 20 * GIB,
    "original/consolidated.pth": 50 * GIB,  # not downloaded by from_pretrained
    "config.json": 1,
}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A fake huggingface_hub with MODEL, a cache at tmp_path, and settable free space.

    Faked in sys.modules: the CPU lane that runs this file installs only pytest.
    `state["cached"]` names files really present under the cache's snapshots/, the
    same view _is_cached's snapshot glob sees.
    """
    state = {"free": 0, "lookups": 0}

    class FakeApi:
        def model_info(self, repo_id, files_metadata=False):
            state["lookups"] += 1
            siblings = [SimpleNamespace(rfilename=f, size=n) for f, n in FILES.items()]
            return SimpleNamespace(sha="abc", siblings=siblings)

    constants = SimpleNamespace(
        HF_HUB_OFFLINE=False, HF_HUB_CACHE=str(tmp_path / "hub")
    )
    fake = SimpleNamespace(HfApi=FakeApi, constants=constants)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    state["hub"] = fake
    state["cache"] = tmp_path / "hub"
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: SimpleNamespace(free=state["free"])
    )
    monkeypatch.delenv(_disk_guard.RESERVE_ENV, raising=False)
    return state


def test_skips_when_the_weights_do_not_fit(hub):
    hub["free"] = 60 * GIB  # 50 GiB of weights leaves 10 GiB, under the 20 GiB reserve
    with pytest.raises(pytest.skip.Exception, match="needs 50.0 GiB.*60.0 GiB free"):
        skip_if_disk_short(MODEL)


def test_runs_when_the_weights_fit(hub):
    hub["free"] = 71 * GIB
    skip_if_disk_short(MODEL)


def test_counts_only_weights_not_yet_cached(hub):
    hub["free"] = 41 * GIB
    (hub["cache"] / "models--org--big-model/snapshots/abc").mkdir(parents=True)
    (hub["cache"] / "models--org--big-model/snapshots/abc" /
     "model-00001-of-00002.safetensors").touch()  # 20 GiB still to download
    skip_if_disk_short(MODEL)


def test_a_fully_cached_model_runs_on_a_full_disk(hub):
    hub["free"] = 0
    snap = hub["cache"] / "models--org--big-model/snapshots/abc"
    snap.mkdir(parents=True)
    for f in FILES:
        if f.endswith(".safetensors"):
            (snap / f).touch()
    skip_if_disk_short(MODEL)


def test_the_reserve_is_configurable(hub, monkeypatch):
    hub["free"] = 55 * GIB
    monkeypatch.setenv(_disk_guard.RESERVE_ENV, "0")
    skip_if_disk_short(MODEL)


def test_offline_does_not_query_the_hub(hub):
    hub["hub"].constants.HF_HUB_OFFLINE = True
    skip_if_disk_short(MODEL)
    assert hub["lookups"] == 0


def test_a_hub_error_does_not_skip(hub, monkeypatch):
    def boom(self, *a, **k):
        raise OSError("no network")

    monkeypatch.setattr(hub["hub"].HfApi, "model_info", boom)
    skip_if_disk_short(MODEL)


def test_an_unreadable_cache_does_not_skip(hub, monkeypatch):
    def denied(model_path, filename):
        raise PermissionError("snapshots")

    hub["free"] = 0
    monkeypatch.setattr(_disk_guard, "_is_cached", denied)
    skip_if_disk_short(MODEL)
