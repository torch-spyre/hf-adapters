# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""HF capture must retain decode state and disable unsupported Spyre kernels."""

from typing import Any

import pytest
import torch
from transformers import AutoModel, Qwen3Config, Qwen3ForCausalLM, StaticCache

from utils.module_discovery import auto_generate_module_config as discovery


def _model() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
    ).eval()


@pytest.mark.parametrize("cache_keyword", ["cache", "past_key_values"])
@torch.no_grad()
def test_native_decode_capture_retains_each_layers_cache(cache_keyword: str) -> None:
    model = _model()
    cache = StaticCache(config=model.config, max_cache_len=12)
    capture = discovery.ModuleInfoCapture(capture_layers={0, 1})
    handles = discovery.register_capture_hooks(model, capture)
    try:
        model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
            use_cache=True,
            **{cache_keyword: cache},
        )
        model(
            input_ids=torch.tensor([[5]]),
            attention_mask=torch.ones(1, 5, dtype=torch.long),
            use_cache=True,
            **{cache_keyword: cache},
        )
    finally:
        for handle in handles:
            handle.remove()

    assert capture.current_model_context["mode"] == "decode"
    discovery.split_module_data_by_phase(capture)
    decoder_entries: list[dict[str, Any]] = [
        info
        for info in capture.module_data.values()
        if info["module_type"] == "Qwen3DecoderLayer"
    ]
    assert len(decoder_entries) == 4
    for info in decoder_entries:
        invocation: list[dict[str, Any]] = info["invocations"][0]
        cache_specs: list[dict[str, Any]] = [
            item for item in invocation if item["type"] == "cache"
        ]
        if info["phase"] == discovery.PHASE_PREFILL:
            assert not cache_specs
            continue
        assert len(cache_specs) == 1
        spec = cache_specs[0]
        assert spec["name"] == "cache"
        assert spec["layer_idx"] == info["layer_index"]
        assert spec["max_cache_len"] == 12
        # Layer 0 has already advanced when layer 1 is captured. Both snapshots
        # must retain the four-token prefix, using their own per-layer lengths.
        assert spec["key"]["shape"] == [1, 1, 4, 16]
        assert spec["value"]["shape"] == [1, 1, 4, 16]
        entry: dict[str, Any] = discovery._build_module_entry_dict(info)
        assert "cache" in entry["forward_inputs"][0]["kwargs"]
        assert "past_key_values" not in entry["forward_inputs"][0]["kwargs"]


@pytest.mark.parametrize(
    "cache_keyword", ["cache", "past_key_values", "past_key_value"]
)
@torch.no_grad()
def test_cache_keyword_is_preserved(cache_keyword: str) -> None:
    model = _model()
    cache = StaticCache(config=model.config, max_cache_len=12)
    model(input_ids=torch.tensor([[1, 2, 3, 4]]), cache=cache, use_cache=True)
    layer = model.model.layers[0]
    capture = discovery.ModuleInfoCapture()
    hook = capture.create_hook("model.layers.0", "Qwen3DecoderLayer", layer)
    hook(layer, (torch.zeros(1, 1, 32),), {cache_keyword: cache})
    info: dict[str, Any] = next(iter(capture.module_data.values()))
    entry: dict[str, Any] = discovery._build_module_entry_dict(info)
    kwargs: dict[str, Any] = entry["forward_inputs"][0]["kwargs"]
    assert set(kwargs) == {cache_keyword}
    assert kwargs[cache_keyword]["cache"]["layer_idx"] == 0


@pytest.mark.parametrize(
    ("device_map", "requested_use_kernels", "expected_use_kernels"),
    [
        (None, None, None),
        ("cpu", None, None),
        ("cuda:0", True, True),
        ("spyre", None, False),
        ("spyre:1", True, False),
        ({"model": "spyre:0", "lm_head": "cpu"}, None, False),
    ],
)
def test_hf_capture_kernel_policy(
    monkeypatch: pytest.MonkeyPatch,
    device_map: str | dict[str, str] | None,
    requested_use_kernels: bool | None,
    expected_use_kernels: bool | None,
) -> None:
    received: dict[str, Any] = {}

    def from_pretrained(model_path: str, **kwargs: Any) -> torch.nn.Module:
        assert model_path == "tiny-capture-model"
        received.update(kwargs)
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(AutoModel, "from_pretrained", from_pretrained)
    kwargs: dict[str, Any] = {"device_map": device_map}
    if requested_use_kernels is not None:
        kwargs["use_kernels"] = requested_use_kernels
    model: torch.nn.Module = discovery.load_model_only("tiny-capture-model", **kwargs)
    assert not model.training
    assert received["device_map"] == device_map
    assert received.get("use_kernels") is expected_use_kernels
    assert received["dtype"] == discovery.DEFAULT_FLOAT_DTYPE
