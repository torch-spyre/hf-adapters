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

"""CPU tests for the per-checkpoint target overrides of the XPress Spyre test."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tests._xpress_helpers import EMBED_ENV, LM_HEAD_ENV, target_vocab

TIED = "UIUC-SSAIL/gemma4-26b-a4b-XPress-b16"
UNTIED = "UIUC-SSAIL/Qwen3-8B-XPress-b16"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(EMBED_ENV, raising=False)
    monkeypatch.delenv(LM_HEAD_ENV, raising=False)


@pytest.fixture
def module():
    """Adapter stand-in whose loaders return the target path they were given."""
    return SimpleNamespace(
        load_target_embedding=lambda target: ("embed", target),
        load_target_lm_head=lambda target: ("head", target),
    )


def _save(path, value):
    save_file({"weight": torch.full((2, 2), float(value))}, str(path))
    return str(path)


def test_defaults_to_registered_target(module):
    assert target_vocab(module, UNTIED) == (
        ("embed", "Qwen/Qwen3-8B"),
        ("head", "Qwen/Qwen3-8B"),
    )


def test_override_leaves_other_drafters_on_their_target(module, monkeypatch, tmp_path):
    monkeypatch.setenv(EMBED_ENV, f"{TIED}={_save(tmp_path / 'g', 1)}")

    embed, head = target_vocab(module, TIED)
    assert embed.unique().tolist() == [1.0] and head is None
    assert target_vocab(module, UNTIED)[0] == ("embed", "Qwen/Qwen3-8B")


def test_each_drafter_gets_its_own_files(module, monkeypatch, tmp_path):
    gemma, qwen = _save(tmp_path / "g", 1), _save(tmp_path / "q", 2)
    monkeypatch.setenv(EMBED_ENV, f"{TIED}={gemma}, {UNTIED}={qwen}")
    monkeypatch.setenv(LM_HEAD_ENV, f"{UNTIED}={_save(tmp_path / 'h', 3)}")

    tied_embed, tied_head = target_vocab(module, TIED)
    embed, head = target_vocab(module, UNTIED)
    assert tied_embed.unique().tolist() == [1.0] and tied_head is None
    assert embed.unique().tolist() == [2.0]
    assert head is not None and head.unique().tolist() == [3.0]


@pytest.mark.parametrize(
    "value, match",
    [
        ("/tmp/embed.safetensors", "expected '<drafter>=<file>'"),
        (f"{UNTIED}=", "expected '<drafter>=<file>'"),
        ("UIUC-SSAIL/typo=/tmp/e", "unknown drafter"),
        (f"{UNTIED}=/tmp/a,{UNTIED}=/tmp/b", "listed twice"),
    ],
)
def test_rejects_malformed_overrides(module, monkeypatch, value, match):
    monkeypatch.setenv(EMBED_ENV, value)
    with pytest.raises(ValueError, match=match):
        target_vocab(module, UNTIED)


def test_rejects_lm_head_without_embedding(module, monkeypatch):
    monkeypatch.setenv(LM_HEAD_ENV, f"{UNTIED}=/tmp/h")
    with pytest.raises(ValueError, match=f"{EMBED_ENV} is not"):
        target_vocab(module, UNTIED)
