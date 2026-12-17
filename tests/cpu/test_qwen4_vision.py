from pathlib import Path

import pytest
import torch
from transformers import AutoModelForImageTextToText, Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForConditionalGeneration,
)

from hf_adapters import hf_qwen4_vision_mm
from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText
from hf_adapters.hf_common import _resolve_tp_plan
from hf_adapters.spyre_tensor_parallel import (
    SPYRE_CPU_PACKED_COLWISE,
    SPYRE_CPU_REPLICATED,
)
from tests._qwen_hybrid_helpers import qwen4_config


def _vision_config(indexer_budget: int = 8) -> Qwen4MoeConfig:
    text_config = qwen4_config()
    text_config.indexer_budget = indexer_budget
    return Qwen4MoeConfig(
        text_config=text_config,
        vision_config={
            "depth": 1,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 2,
            "out_hidden_size": 128,
            "num_position_embeddings": 16,
            "patch_size": 4,
        },
        image_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )


@torch.no_grad()
@pytest.mark.parametrize("indexer_budget", [8, 256], ids=["indexed", "dense"])
def test_qwen4_vision_generation_matches_stock(
    tmp_path: Path, indexer_budget: int
) -> None:
    torch.random.default_generator.manual_seed(42)
    stock = Qwen4MoeForConditionalGeneration(_vision_config(indexer_budget)).eval()
    stock.save_pretrained(tmp_path)
    input_ids = torch.tensor(
        [[5] * 3 + [122, 121, 121, 121, 121, 123] + [6] * 61, [0] * 63 + [7] * 7]
    )
    image_batch = {
        "input_ids": input_ids,
        "attention_mask": (input_ids != 0).long(),
        "pixel_values": torch.randn(16, 3 * 2 * 4 * 4),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "mm_token_type_ids": (input_ids == 121).int(),
    }
    text_ids = torch.tensor([[5, 6, 7]])
    text_batch = {"input_ids": text_ids, "attention_mask": torch.ones_like(text_ids)}
    expected = [
        stock.generate(
            **batch, max_new_tokens=3, return_dict_in_generate=True, output_logits=True
        )
        for batch in (image_batch, text_batch)
    ]

    model = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    assert "model.visual" in model._spyre_cpu_submodules
    assert "model.language_model.layers.0.ple" in model._spyre_cpu_submodules
    assert (
        "model.language_model.layers.1.self_attn.indexer" in model._spyre_cpu_submodules
    )
    with torch.compiler.set_stance("force_eager"):
        for batch, reference in zip((image_batch, text_batch), expected, strict=True):
            actual = model.generate(
                **batch,
                max_new_tokens=3,
                return_dict_in_generate=True,
                output_logits=True,
            )
            torch.testing.assert_close(actual.sequences, reference.sequences)
            torch.testing.assert_close(
                actual.logits, reference.logits, atol=2e-5, rtol=2e-4
            )


def test_qwen4_vlm_tp_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _vision_config().save_pretrained(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "2")
    plan, _ = _resolve_tp_plan(
        tmp_path, AutoModelForImageTextToText, "auto", hf_qwen4_vision_mm
    )
    assert plan["model.visual.patch_embed.proj"] == SPYRE_CPU_REPLICATED
    layer = "model.language_model.layers.1"
    assert plan["model.language_model.layers.0.ple"] == SPYRE_CPU_REPLICATED
    assert plan[f"{layer}.self_attn.indexer"] == SPYRE_CPU_REPLICATED
    assert plan[f"{layer}.mlp.gate"] == SPYRE_CPU_REPLICATED
    assert (
        plan["model.language_model.layers.*.mlp.experts.gate_up_proj"]
        == SPYRE_CPU_PACKED_COLWISE
    )
