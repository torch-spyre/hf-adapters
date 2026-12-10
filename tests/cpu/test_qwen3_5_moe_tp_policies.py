# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep Qwen3.5 expert TP placement explicit across upstream plan changes."""

from types import ModuleType
from unittest.mock import Mock

import pytest
from transformers import AutoModelForCausalLM, Qwen3_5MoeTextConfig

from hf_adapters import hf_qwen3_5_moe
from hf_adapters.hf_common import _resolve_tp_plan
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_CPU_PACKED_COLWISE,
    SPYRE_CPU_ROWWISE,
    SPYRE_MOE_EXPERTS,
)


def _resolve_qwen_plan(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    tp_plan: dict[str, str] | str = "auto",
    *,
    adapter_module: ModuleType | None = hf_qwen3_5_moe,
) -> dict[str, str]:
    config = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    monkeypatch.setenv("WORLD_SIZE", str(tp_size))
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained", Mock(return_value=config)
    )
    plan: dict[str, str]
    plan, _ = _resolve_tp_plan(
        "test/qwen3_5_moe", AutoModelForCausalLM, tp_plan, adapter_module
    )
    return plan


@pytest.mark.parametrize("tp_size", [2, 4])
def test_qwen_moe_resolver_keeps_expert_shards_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tp_size: int
) -> None:
    plan = _resolve_qwen_plan(monkeypatch, tp_size)
    assert plan["model.layers.*.mlp.experts.gate_up_proj"] == SPYRE_CPU_PACKED_COLWISE
    assert plan["model.layers.*.mlp.experts.down_proj"] == SPYRE_CPU_ROWWISE
    assert plan["model.layers.*.mlp.experts"] == SPYRE_MOE_EXPERTS


def test_explicit_qwen_moe_plan_keeps_caller_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _resolve_qwen_plan(monkeypatch, tp_size=2, tp_plan={})
    assert not any(".experts" in name for name in plan)


def test_qwen_moe_auto_plan_without_adapter_keeps_upstream_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _resolve_qwen_plan(monkeypatch, tp_size=2, adapter_module=None)
    assert not any(".experts" in name for name in plan)
