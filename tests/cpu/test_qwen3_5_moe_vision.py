from pathlib import Path

import pytest
import torch
from transformers import AutoModelForImageTextToText, Qwen3_5MoeConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForConditionalGeneration,
)

from hf_adapters import hf_qwen3_5_moe_vision_mm
from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText
from hf_adapters.hf_common import _resolve_tp_plan
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_CPU_PACKED_COLWISE,
    SPYRE_CPU_REPLICATED,
    SPYRE_CPU_ROWWISE,
    SPYRE_MOE_EXPERTS,
    SPYRE_REPLICATED_LINEAR,
)
from tests.cpu.conftest import _set_rope_dtype


def _tiny_config() -> Qwen3_5MoeConfig:
    return Qwen3_5MoeConfig(
        image_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
        text_config=Qwen3_5MoeTextConfig(
            vocab_size=128,
            hidden_size=128,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            pad_token_id=0,
        ),
        vision_config=Qwen3_5MoeVisionConfig(
            depth=1,
            hidden_size=64,
            intermediate_size=128,
            num_heads=1,
            out_hidden_size=128,
            patch_size=4,
            num_position_embeddings=16,
        ),
    )


@torch.no_grad()
@pytest.mark.parametrize("with_image", [True, False])
def test_qwen35_moe_vlm_matches_stock(tmp_path: Path, with_image: bool) -> None:
    torch.manual_seed(42)
    stock = Qwen3_5MoeForConditionalGeneration(_tiny_config()).eval()
    stock.save_pretrained(tmp_path)
    tokens = [5] * 60 + [122, 121, 121, 121, 121, 123] + [6] * 61
    if not with_image:
        tokens = [5, 6, 7]
    input_ids = torch.tensor([tokens])
    batch: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }
    if with_image:
        batch.update(
            pixel_values=torch.randn(16, 3 * 2 * 4 * 4),
            image_grid_thw=torch.tensor([[1, 4, 4]]),
            mm_token_type_ids=(input_ids == 121).long(),
        )
    expected = stock.generate(
        **batch, max_new_tokens=3, return_dict_in_generate=True, output_logits=True
    )

    model = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    _set_rope_dtype(model, torch.float32)
    with torch.compiler.set_stance("force_eager"):
        actual = model.generate(
            **batch, max_new_tokens=3, return_dict_in_generate=True, output_logits=True
        )
    assert set(model._spyre_cpu_submodules) == {
        "model.visual",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.1.mlp.gate",
    }
    torch.testing.assert_close(actual.sequences, expected.sequences)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-5, rtol=2e-4)


def test_qwen35_moe_vlm_tp_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tiny_config().save_pretrained(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "2")
    plan, _ = _resolve_tp_plan(
        tmp_path, AutoModelForImageTextToText, "auto", hf_qwen3_5_moe_vision_mm
    )
    prefix = "model.language_model.layers.*.mlp.experts"
    assert plan[prefix] == SPYRE_MOE_EXPERTS
    assert plan[f"{prefix}.gate_up_proj"] == SPYRE_CPU_PACKED_COLWISE
    assert plan[f"{prefix}.down_proj"] == SPYRE_CPU_ROWWISE
    assert plan["model.language_model.layers.0.mlp.gate"] == SPYRE_CPU_REPLICATED
    assert plan["model.visual.patch_embed.proj"] == SPYRE_CPU_REPLICATED
    assert plan["model.visual.blocks.0.attn.qkv"] == SPYRE_CPU_REPLICATED
    assert (
        plan["model.language_model.layers.1.self_attn.q_proj"]
        == SPYRE_REPLICATED_LINEAR
    )
