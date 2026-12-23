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

"""Exercise Gemma adapter policies through the actual TP-plan resolver."""

from types import ModuleType
from unittest.mock import Mock

import pytest
from transformers import AutoModelForCausalLM, Gemma4TextConfig

from hf_adapters import hf_gemma4, hf_gemma4_moe
from hf_adapters.hf_common import _resolve_tp_plan
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_COLWISE,
    SPYRE_CPU_PACKED_COLWISE,
    SPYRE_CPU_ROWWISE,
    SPYRE_GROUPED_COLWISE_PREFIX,
    SPYRE_MOE_EXPERTS,
)


def _resolve_gemma_plan(
    monkeypatch: pytest.MonkeyPatch,
    adapter_module: ModuleType,
    tp_size: int,
    tp_plan: dict[str, str] | str = "auto",
) -> dict[str, str]:
    config = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=512,
        global_head_dim=512,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=adapter_module is hf_gemma4_moe,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=128,
    )
    monkeypatch.setenv("WORLD_SIZE", str(tp_size))
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained", Mock(return_value=config)
    )
    plan: dict[str, str]
    plan, _ = _resolve_tp_plan(
        "test/gemma4",
        AutoModelForCausalLM,
        tp_plan,
        adapter_module=adapter_module,
    )
    return plan


@pytest.mark.parametrize("adapter_module", [hf_gemma4, hf_gemma4_moe])
def test_gemma_tp4_resolver_preserves_whole_kv_heads(
    monkeypatch: pytest.MonkeyPatch, adapter_module: ModuleType
) -> None:
    plan = _resolve_gemma_plan(monkeypatch, adapter_module, tp_size=4)
    for index in range(2):
        for projection in ("k_proj", "v_proj"):
            assert plan[f"model.layers.{index}.self_attn.{projection}"] == (
                f"{SPYRE_GROUPED_COLWISE_PREFIX}_2"
            )
    assert plan["model.layers.*.self_attn.q_proj"] == SPYRE_COLWISE


@pytest.mark.parametrize("tp_size", [2, 4])
def test_gemma_moe_resolver_keeps_expert_shards_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tp_size: int
) -> None:
    plan = _resolve_gemma_plan(monkeypatch, hf_gemma4_moe, tp_size)
    assert plan["model.layers.*.experts.gate_up_proj"] == SPYRE_CPU_PACKED_COLWISE
    assert plan["model.layers.*.experts.down_proj"] == SPYRE_CPU_ROWWISE
    assert plan["model.layers.*.experts"] == SPYRE_MOE_EXPERTS


def test_explicit_gemma_moe_plan_keeps_caller_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _resolve_gemma_plan(monkeypatch, hf_gemma4_moe, tp_size=2, tp_plan={})
    assert not any(".experts" in name for name in plan)
