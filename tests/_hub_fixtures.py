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

"""Which Hub dataset files the tests download, and the commit they pin.

``.github/cache_config/hf_models_and_datasets.yaml`` is the single source of
truth for the revision: the nightly cache job warms the files it lists at the
commit it pins, and every test must request that same commit. Asking for a
floating revision such as ``main`` instead resolves through the cache's
``refs/main`` pointer, which any later warm-up advances to the newest upstream
commit — stranding fixtures fetched at an earlier commit, which then fail under
``HF_HUB_OFFLINE=1`` with ``LocalEntryNotFoundError`` though their bytes are
still on disk.

Declaring the fixtures here, rather than beside the helpers that load them, keeps
this module free of torch so ``tests/test_cache_config_fixtures.py`` can check
the declarations against that config on the bare CPU lane.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_CONFIG_DIR = REPO_ROOT / ".github" / "cache_config"
if str(CACHE_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CACHE_CONFIG_DIR))

import manage_cache  # noqa: E402

DOCUMENTATION_IMAGES = "huggingface/documentation-images"

#: The cat image used as the single-image fixture for VLM, CLIP, and SigLIP tests.
SAMPLE_IMAGE = {
    "repo_id": DOCUMENTATION_IMAGES,
    "filename": "pipeline-cat-chonk.jpeg",
    "repo_type": "dataset",
}

#: Diverse sample images for multi-image smoke tests, each with a short ``label``
#: (used in test output) and a ``prompt`` suited to the scene.
SMOKE_TEST_IMAGES: list[dict] = [
    {
        "label": "cat",
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "pipeline-cat-chonk.jpeg",
        "repo_type": "dataset",
        "prompt": "Describe what you see in this image.",
    },
    {
        "label": "bee",
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "bee.jpg",
        "repo_type": "dataset",
        "prompt": "What type of insect is shown in the image?",
    },
    {
        "label": "car",
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "transformers/tasks/car.jpg",
        "repo_type": "dataset",
        "prompt": "What type of vehicle is shown in this image?",
    },
    {
        "label": "rabbit",
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "transformers/rabbit.png",
        "repo_type": "dataset",
        "prompt": "Describe the animal in this image.",
    },
    {
        "label": "owl",
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "transformers/tasks/owl.jpg",
        "repo_type": "dataset",
        "prompt": "What do you see in this image?",
    },
]


DUMMY_AUDIO = "hf-internal-testing/dummy-audio-samples"

#: Real speech: five English clips, 16 kHz mono 16-bit WAV (read with ``wave``, no
#: audio library), each shorter than one encoder window. ``text`` is what is spoken.
SPEECH_CLIPS: list[dict] = [
    {  # podcast-style conversation
        "repo_id": DUMMY_AUDIO,
        "filename": "en-Alice_woman.wav",
        "text": "so just to clarify we've had nineteen to twenty year olds on our "
        "podcast so far and if you don't mind me asking how old are you",
    },
    {  # LibriSpeech audiobook utterance
        "repo_id": DUMMY_AUDIO,
        "filename": "librispeech_mr_quilter.wav",
        "text": "mister quilter is the apostle of the middle classes and we are "
        "glad to welcome his gospel",
    },
    {  # news, proper nouns
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "blog/open_asr_leaderboard/proper_noun.wav",
        "text": "he's in quincy massachusetts getting slammed from more than two "
        "feet of snow from this storm",
    },
    {  # short read sentence
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "blog/speecht5/speech_original.wav",
        "text": "a man said to the universe sir i exist",
    },
    {  # conversational
        "repo_id": DOCUMENTATION_IMAGES,
        "filename": "blog/open_asr_leaderboard/conv.wav",
        "text": "could be a bit of both yeah probably a little bit of both but "
        "last year there was a warm",
    },
]


def fixtures_in_use() -> set[tuple[str, str]]:
    """``(repo_id, filename)`` for every dataset fixture the tests download."""
    return {(SAMPLE_IMAGE["repo_id"], SAMPLE_IMAGE["filename"])} | {
        (entry["repo_id"], entry["filename"])
        for entry in (*SMOKE_TEST_IMAGES, *SPEECH_CLIPS)
    }


def declared_dataset_files(
    config_file: str | Path | None = None,
) -> list[manage_cache.DatasetFile]:
    """Every dataset fixture the cache job warms, from the shared config."""
    if config_file is None:
        return manage_cache.cache_warmed_dataset_files()
    return manage_cache.cache_warmed_dataset_files(config_file)


def declared_dataset_revisions(
    config_file: str | Path | None = None,
) -> dict[str, str]:
    """The pinned revision per dataset repo, from the shared config."""
    if config_file is None:
        return manage_cache.dataset_revisions()
    return manage_cache.dataset_revisions(config_file)


def is_pinned_revision(revision: str) -> bool:
    """Whether ``revision`` is a full commit SHA, the only form that pins a snapshot."""
    return manage_cache.COMMIT_SHA_RE.fullmatch(revision) is not None


@cache
def dataset_revision(repo_id: str) -> str:
    """The commit the cache job warmed ``repo_id`` at; pass to ``hf_hub_download``."""
    revisions = manage_cache.dataset_revisions()
    if repo_id not in revisions:
        raise KeyError(
            f"Dataset {repo_id} is not declared in "
            f"{manage_cache.DEFAULT_CACHE_CONFIG_PATH}. Add it there, with the "
            "files this test needs and a pinned revision, so the cache job warms "
            "them before offline CI reads them."
        )
    return revisions[repo_id]
