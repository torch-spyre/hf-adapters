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
Offline unit test for ``hf_common.get_backbone`` decoder resolution.

``get_backbone`` is shared by every adapter. It descends from a task wrapper's
backbone into the nested decoder: ``language_model`` (Gemma 4, ...) or, for
Idefics3, ``text_model``. A bare dual-tower model (CLIP/SigLIP) has its own
``text_model`` that is *not* a backbone and must not be returned as one.

Uses tiny stand-in modules, so nothing is downloaded or initialised.
"""

from torch import nn

from hf_adapters import hf_common


class _Idefics3Backbone(nn.Module):
    """Stand-in for ``Idefics3Model``: vision tower plus ``text_model``."""

    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.Identity()
        self.text_model = nn.Identity()


class _Idefics3Wrapper(nn.Module):
    """Stand-in for ``Idefics3ForConditionalGeneration`` (``base_model_prefix``)."""

    base_model_prefix = "model"

    def __init__(self) -> None:
        super().__init__()
        self.model = _Idefics3Backbone()
        self.lm_head = nn.Identity()


class _DualTower(nn.Module):
    """Stand-in for a bare ``SiglipModel``: own ``text_model``, no backbone attr."""

    base_model_prefix = "siglip"

    def __init__(self) -> None:
        super().__init__()
        self.text_model = nn.Identity()
        self.vision_model = nn.Identity()


class _LanguageModelBackbone(nn.Module):
    """Stand-in for a multimodal backbone exposing ``language_model``."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Identity()
        self.text_model = nn.Identity()


class _LanguageModelWrapper(nn.Module):
    base_model_prefix = "model"

    def __init__(self) -> None:
        super().__init__()
        self.model = _LanguageModelBackbone()


def test_idefics3_wrapper_returns_text_model() -> None:
    wrapper = _Idefics3Wrapper()

    assert hf_common.get_backbone(wrapper) is wrapper.model.text_model


def test_bare_dual_tower_returns_itself() -> None:
    model = _DualTower()

    assert hf_common.get_backbone(model) is model


def test_language_model_takes_precedence_over_text_model() -> None:
    wrapper = _LanguageModelWrapper()

    assert hf_common.get_backbone(wrapper) is wrapper.model.language_model
