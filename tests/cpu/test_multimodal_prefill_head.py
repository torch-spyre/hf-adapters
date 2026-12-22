# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise every multimodal prefill hook with a real vocabulary projection."""

from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Qwen2VLImageProcessor, Qwen3VLVideoProcessor, TokenizersBackend

from hf_adapters import (
    _qwen_multimodal,
    _qwen_vision,
    auto_spyre_model,
    hf_common,
    hf_qwen4_vision_mm,
)


def _adapter_id(adapter: ModuleType) -> str:
    return adapter.__name__


VLM_ADAPTERS: list[ModuleType] = sorted(
    set(auto_spyre_model.IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING.values()),
    key=_adapter_id,
)


def _is_qwen_prefill(hook: Any) -> bool:
    return isinstance(hook, partial) and hook.func in (
        _qwen_multimodal.prefill_forward,
        _qwen_vision.prefill_forward,
    )


@pytest.mark.parametrize("has_compat_tokenizer", [True, False])
def test_qwen4_processor_dispatch(
    tmp_path: Path, has_compat_tokenizer: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if has_compat_tokenizer:
        compat_dir = tmp_path / "tokenizer-compat"
        compat_dir.mkdir()
        (compat_dir / "tokenizer.json").touch()

    monkeypatch.setattr(
        auto_spyre_model,
        "resolve_adapter_module",
        Mock(return_value=hf_qwen4_vision_mm),
    )
    stock_loader = Mock()
    tokenizer_loader = Mock()
    processor_factory = Mock()
    monkeypatch.setattr(hf_qwen4_vision_mm, "AutoProcessor", stock_loader)
    monkeypatch.setattr(hf_qwen4_vision_mm, "load_tokenizer", tokenizer_loader)
    monkeypatch.setattr(hf_qwen4_vision_mm, "Qwen2VLImageProcessor", Mock())
    monkeypatch.setattr(hf_qwen4_vision_mm, "Qwen3VLVideoProcessor", Mock())
    monkeypatch.setattr(hf_qwen4_vision_mm, "Qwen3VLProcessor", processor_factory)

    processor = auto_spyre_model.AutoSpyreModelForImageTextToText.load_processor(
        tmp_path, trust_remote_code=False, local_files_only=True
    )

    if has_compat_tokenizer:
        stock_loader.from_pretrained.assert_not_called()
        tokenizer_loader.assert_called_once_with(
            tmp_path,
            tokenizer_subfolder="tokenizer-compat",
            trust_remote_code=False,
            local_files_only=True,
        )
        assert processor is processor_factory.return_value
    else:
        tokenizer_loader.assert_not_called()
        stock_loader.from_pretrained.assert_called_once_with(
            tmp_path, trust_remote_code=False, local_files_only=True
        )
        assert processor is stock_loader.from_pretrained.return_value


@pytest.mark.parametrize("model_subfolder", ["", "model"])
def test_qwen4_processor_from_offline_cache(
    tmp_path: Path, model_subfolder: str
) -> None:
    revision = "a" * 40
    model_dir = (
        tmp_path / "models--test--qwen4" / "snapshots" / revision / model_subfolder
    )
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(model_dir / "tokenizer-compat")
    Qwen2VLImageProcessor().save_pretrained(model_dir)
    Qwen3VLVideoProcessor().save_pretrained(model_dir)

    processor = hf_qwen4_vision_mm.load_processor(
        "test/qwen4",
        subfolder=model_subfolder,
        cache_dir=tmp_path,
        revision=revision,
        local_files_only=True,
    )

    assert processor.tokenizer.encode("hello") == [1]
    assert processor.chat_template == tokenizer.chat_template


@pytest.mark.parametrize("adapter", VLM_ADAPTERS, ids=_adapter_id)
@pytest.mark.parametrize("batch_size", [1, 2])
@torch.no_grad()
def test_multimodal_prefill_projects_only_requested_rows(
    monkeypatch: pytest.MonkeyPatch, adapter: ModuleType, batch_size: int
) -> None:
    torch.manual_seed(5)
    ids = torch.arange(1, 9).expand(batch_size, -1).clone()
    hidden = torch.randn(batch_size, ids.shape[1], 64)
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(64, 129, bias=False)
    model.config = SimpleNamespace(
        enable_moe_block=True,
        use_bidirectional_attention=None,
        text_config=SimpleNamespace(vocab_size=129),
    )
    model._spyre_has_ple = False
    backbone_rows: list[int] = []
    head_rows: list[int] = []

    def backbone(
        model: torch.nn.Module,
        inputs_embeds: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        backbone_rows.append(inputs_embeds.shape[1])
        return inputs_embeds * 2

    def head(value: torch.Tensor) -> torch.Tensor:
        head_rows.append(value.shape[1])
        # Keep the prepared head's postprocessing in the exercised path.
        return torch.tanh(model.lm_head(value) / 2) * 2

    model._spyre_lm_head_forward = head
    kwargs: dict[str, Any] = dict(
        model=model,
        input_ids=ids,
        position_ids=ids - 1,
        attention_mask=torch.zeros(batch_size, 1, 8, 8),
        key_caches=[],
        value_caches=[],
        cache_index=torch.arange(8),
        prefill_context=None,
        pixel_values=None,
    )
    if adapter.__name__.endswith("hf_gemma4_mm"):
        monkeypatch.setattr(adapter, "_image_features", Mock(return_value=None))
        monkeypatch.setattr(
            adapter, "_embed_and_scatter", Mock(return_value=(hidden, None, ids))
        )
        monkeypatch.setattr(adapter.hf_gemma4, "_run_blocks_over_embeds", backbone)
        kwargs.update(image_position_ids=None, mm_token_type_ids=torch.zeros_like(ids))
    elif adapter.__name__.endswith("hf_muse_glimmer_mm"):
        monkeypatch.setattr(
            adapter, "_prepare_prefill_inputs", Mock(return_value=hidden)
        )
        monkeypatch.setattr(adapter, "_run_backbone_from_embeds", backbone)
        model.config.image_token_id = 127
        model.config.video_token_id = 128
        kwargs["image_grid_thw"] = None
    elif _is_qwen_prefill(adapter._prefill_forward):
        passes_token_ids = adapter._prefill_forward.func is _qwen_vision.prefill_forward
        model.model = SimpleNamespace(
            language_model=SimpleNamespace(embed_tokens=torch.nn.Embedding(9, 64)),
            rope_deltas=torch.full((batch_size, 1), -3),
        )

        def embed(model: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
            return hidden.gather(1, (tokens - 1).unsqueeze(-1).expand(-1, -1, 64))

        def qwen_backbone(
            model: torch.nn.Module,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            mask: torch.Tensor,
            key_caches: list[torch.Tensor],
            value_caches: list[torch.Tensor],
            cache_index: torch.Tensor,
            *,
            inputs_embeds: torch.Tensor,
        ) -> torch.Tensor:
            torch.testing.assert_close(positions, (ids - 1)[:, cache_index])
            if passes_token_ids:
                torch.testing.assert_close(input_ids, ids[:, cache_index])
            else:
                assert input_ids is None
            assert torch.all(model.model.rope_deltas == 0)
            return backbone(model, inputs_embeds)

        if passes_token_ids:
            monkeypatch.setattr(_qwen_vision, "embed_text_tokens", embed)
            monkeypatch.setitem(
                adapter._prefill_forward.keywords, "backbone_forward", qwen_backbone
            )
        else:
            monkeypatch.setattr(_qwen_multimodal, "embed_text_tokens", embed)
            monkeypatch.setattr(
                adapter,
                "_prefill_forward",
                partial(_qwen_multimodal.prefill_forward, qwen_backbone),
            )
        kwargs.update(
            attention_mask=torch.zeros(batch_size, 1, 4, 8),
            prefill_context=hf_common.PrefillContext(
                4,
                lambda start: hf_common.build_prefill_mask(
                    batch_size, 4, 8, 0, query_start=start
                ),
            ),
        )
    else:
        monkeypatch.setattr(adapter, "embed_text_tokens", Mock(return_value=hidden))
        mask_shape = (
            (batch_size, 8, 1)
            if adapter.__name__.endswith("hf_granite_vision_mm")
            else (batch_size, 8)
        )
        monkeypatch.setattr(
            adapter,
            "_vision_mask",
            Mock(return_value=torch.zeros(mask_shape, dtype=torch.bool)),
        )
        feature_fn = (
            "_deepstack_features"
            if adapter.__name__.endswith("hf_granite_vision_mm")
            else "_image_features"
        )
        monkeypatch.setattr(adapter, feature_fn, Mock(return_value=None))
        monkeypatch.setattr(adapter, "_run_text_backbone", backbone)
        kwargs["image_sizes"] = None

    reference = adapter._prefill_forward(**kwargs)
    actual = adapter._prefill_forward(**kwargs, logits_to_keep=1)
    assert reference.shape == (batch_size, 8, 129)
    assert actual.shape == (batch_size, 1, 129)
    torch.testing.assert_close(actual, reference[:, -1:, :])
    if _is_qwen_prefill(adapter._prefill_forward):
        across_chunks = adapter._prefill_forward(**kwargs, logits_to_keep=6)
        torch.testing.assert_close(across_chunks, reference[:, -6:, :])
        assert backbone_rows == [4] * 6
        assert head_rows == [8, 1, 6]
        with pytest.raises(ValueError, match="mm_token_type_ids is required"):
            adapter._prefill_forward(
                **(
                    kwargs
                    | {
                        "pixel_values": torch.zeros(1, 3),
                        "image_grid_thw": torch.ones(1, 3, dtype=torch.long),
                    }
                )
            )
    else:
        assert backbone_rows == [8, 8]
        assert head_rows == [8, 1]


@pytest.mark.parametrize("adapter", VLM_ADAPTERS, ids=_adapter_id)
def test_multimodal_generate_requests_last_token(
    monkeypatch: pytest.MonkeyPatch, adapter: ModuleType
) -> None:
    model = torch.nn.Module()
    monkeypatch.setattr(
        auto_spyre_model, "resolve_adapter_module", Mock(return_value=adapter)
    )
    monkeypatch.setattr(
        auto_spyre_model.AutoSpyreModel,
        "from_pretrained",
        classmethod(Mock(return_value=model)),
    )
    expected = object()

    def generate(
        forward: Any, actual_model: Any, ids: torch.Tensor, **kwargs: Any
    ) -> object:
        assert actual_model is model
        prefill: Any = kwargs["prefill_fn"]
        adapter_prefill = adapter._prefill_forward
        if isinstance(adapter_prefill, partial):
            assert prefill.func is adapter_prefill.func
            assert prefill.args == adapter_prefill.args
            assert all(
                prefill.keywords[name] is value
                for name, value in adapter_prefill.keywords.items()
            )
        else:
            assert prefill.func is adapter_prefill
        assert prefill.keywords["logits_to_keep"] == 1
        assert "prefill_inputs_fn" not in kwargs
        assert "prefill_backbone_fn" not in kwargs
        if _is_qwen_prefill(adapter._prefill_forward):
            assert kwargs["token_aligned_inputs"] == {}
        return expected

    monkeypatch.setattr(hf_common, "generate", generate)
    loaded = auto_spyre_model.AutoSpyreModelForImageTextToText.from_pretrained(
        "tiny-vlm"
    )
    required_names: tuple[str, ...] = getattr(
        adapter, "_GENERATION_REQUIRED_INPUT_NAMES", adapter._GENERATION_INPUT_NAMES
    )
    processor_inputs = {
        name: torch.zeros((1, 1), dtype=torch.long) for name in required_names
    }
    assert loaded.generate(torch.tensor([[1]]), **processor_inputs) is expected
