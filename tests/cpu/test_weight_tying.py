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

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from hf_adapters.hf_common import disable_weight_tying


def _tiny_llama(*, tied: bool) -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=65,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            max_position_embeddings=64,
            tie_word_embeddings=tied,
        )
    )


@pytest.mark.parametrize("tied", [False, True], ids=["distinct-in-checkpoint", "tied"])
def test_tie_weights_preserves_the_loaded_output_projection(tmp_path, tied):
    stock = _tiny_llama(tied=tied)
    with torch.no_grad():
        stock.get_input_embeddings().weight.fill_(1)
        if not tied:
            stock.lm_head.weight.fill_(2)
    stock.save_pretrained(tmp_path)
    # Both configs request tying. Only one checkpoint actually shares weights;
    # the other reproduces Mistral Small's distinct, trained output head.
    stock.config.tie_word_embeddings = True
    stock.config.save_pretrained(tmp_path)

    model = AutoSpyreModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    head = model.get_output_embeddings()
    weight = head.weight
    assert weight is not model.get_input_embeddings().weight
    hidden = torch.eye(1, 128, dtype=weight.dtype)
    expected = stock.lm_head(hidden.float()).to(weight.dtype)

    model.tie_weights()
    model.tie_weights(recompute_mapping=False)
    assert head.weight is weight
    torch.testing.assert_close(head(hidden)[:, :65], expected)

    # The override belongs to the prepared instance only.
    stock.tie_weights()
    assert stock.lm_head.weight is stock.get_input_embeddings().weight


def test_nested_transformers_model_cannot_retie_its_own_head():
    inner = _tiny_llama(tied=False)
    inner.config.tie_word_embeddings = True
    weight = inner.lm_head.weight
    disable_weight_tying(torch.nn.ModuleList([inner]))
    inner.tie_weights()
    assert inner.lm_head.weight is weight
