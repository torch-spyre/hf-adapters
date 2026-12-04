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


try:
    from hf_adapters._version import __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version

    try:
        __version__ = _pkg_version("hf-adapters-spyre")
    except PackageNotFoundError:
        __version__ = "0.0.0"

from hf_adapters.auto_spyre_model import (
    AutoSpyreModel,
    AutoSpyreModelForCausalLM,
    AutoSpyreModelForCTC,
    AutoSpyreModelForDecision,
    AutoSpyreModelForImageTextToText,
    AutoSpyreModelForMaskedLM,
    AutoSpyreModelForQuestionAnswering,
    AutoSpyreModelForRNNT,
    AutoSpyreModelForSequenceClassification,
    AutoSpyreModelForTDT,
    AutoSpyreModelForTokenClassification,
)
from hf_adapters.hf_common import encode_prompts

__all__ = [
    "__version__",
    "AutoSpyreModel",
    "AutoSpyreModelForCausalLM",
    "AutoSpyreModelForCTC",
    "AutoSpyreModelForDecision",
    "AutoSpyreModelForImageTextToText",
    "AutoSpyreModelForMaskedLM",
    "AutoSpyreModelForQuestionAnswering",
    "AutoSpyreModelForRNNT",
    "AutoSpyreModelForSequenceClassification",
    "AutoSpyreModelForTDT",
    "AutoSpyreModelForTokenClassification",
    "encode_prompts",
]
