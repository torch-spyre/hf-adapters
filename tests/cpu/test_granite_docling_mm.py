"""Check tiled Granite Docling prefill and cached decode against stock HF."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest
import torch
from transformers import GraniteDoclingConfig, GraniteDoclingForConditionalGeneration
from transformers.generation.utils import GenerateDecoderOnlyOutput

from hf_adapters.auto_spyre_model import AutoSpyreModelForImageTextToText

_Callable = TypeVar("_Callable", bound=Callable[..., Any])


def _without_compile(function: _Callable, **kwargs: Any) -> _Callable:
    return function


@pytest.mark.parametrize("fine_route", [False, True], ids=["coarse", "fine"])
@torch.no_grad()
def test_granite_docling_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fine_route: bool
) -> None:
    torch.random.default_generator.manual_seed(493)
    config = GraniteDoclingConfig(
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 256,
            "vocab_size": 129,
            "pad_token_id": 0,
            "eos_token_id": None,
            "bos_token_id": 1,
        },
        vision_config={
            "image_size": 16,
            "patch_size": 4,
            "hidden_size": 144,
            "intermediate_size": 176,
            "out_hidden_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "scale_factor": 2,
            "deepstack_visual_indexes": [0, 2],
            "use_fine_route": fine_route,
        },
        image_token_id=128,
        pad_token_id=0,
    )
    stock = GraniteDoclingForConditionalGeneration(config).eval()
    stock.save_pretrained(tmp_path)

    tokens_per_tile = 16 if fine_route else 4
    image_tokens = [config.image_token_id] * tokens_per_tile
    input_ids = torch.tensor(
        [
            [1, *image_tokens, *image_tokens, 12],
            [0] * tokens_per_tile + [1, *image_tokens, 13],
        ]
    )
    image_inputs = {
        "pixel_values": torch.randn(2, 2, 3, 16, 16),
        "pixel_attention_mask": torch.tensor([[True, True], [True, False]]),
    }
    if fine_route:
        image_inputs["tile_fine_mask"] = torch.ones(2, dtype=torch.bool)
    options: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(0).long(),
        "max_new_tokens": 4,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_scores": True,
        **image_inputs,
    }
    expected = stock.generate(**options)

    monkeypatch.setattr(torch, "compile", _without_compile)
    adapted = AutoSpyreModelForImageTextToText.from_pretrained(
        tmp_path, dtype=torch.float32
    )
    actual = adapted.generate(**options)

    assert (
        isinstance(expected, GenerateDecoderOnlyOutput) and expected.scores is not None
    )
    assert isinstance(actual, GenerateDecoderOnlyOutput) and actual.scores is not None
    torch.testing.assert_close(actual.sequences, expected.sequences)
    for actual_scores, expected_scores in zip(
        actual.scores, expected.scores, strict=True
    ):
        torch.testing.assert_close(actual_scores, expected_scores, rtol=1e-4, atol=1e-5)
