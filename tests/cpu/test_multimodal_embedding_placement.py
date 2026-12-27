# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared placement guarantees for the Qwen/Nemotron multimodal adapters."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from transformers import Qwen3VLTextModel

from hf_adapters import hf_qwen3_vl_embedding
from tests._multimodal_embedding_helpers import forbid_model_device_moves
from tests.cpu.test_qwen3_vl_embedding import _config, _eager


@pytest.mark.parametrize("backend_enabled", [False, True])
@pytest.mark.parametrize("opt_in", [False, True])
def test_sentence_transformers_device_opt_in(
    monkeypatch: pytest.MonkeyPatch, backend_enabled: bool, opt_in: bool
) -> None:
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    monkeypatch.setattr(torch, "compile", _eager)
    backbone = Qwen3VLTextModel(_config().text_config).eval()
    model = SentenceTransformer(modules=[backbone], device="cpu")
    setattr(model, "_spyre_backend", backend_enabled)
    if opt_in:
        hf_qwen3_vl_embedding.prepare_for_spyre(backbone)
    # Simulate mixed CPU/accelerator placement without requiring hardware.
    projection: torch.nn.Linear = backbone.layers[0].self_attn.q_proj
    projection.to("meta")

    def forbid_parameter_scan(
        *args: Any, **kwargs: Any
    ) -> Iterator[torch.nn.Parameter]:
        raise AssertionError("Device selection must not scan ST parameters")

    monkeypatch.setattr(model, "parameters", forbid_parameter_scan)
    assert model.device == torch.device("meta" if backend_enabled and opt_in else "cpu")
    # The override follows current placement rather than caching a stale device.
    projection.to_empty(device="cpu")
    assert model.device == torch.device("cpu")


class _PlacementFrontend(torch.nn.Module):
    """Exercise real ST encode routing with simulated accelerator weights."""

    def __init__(self: "_PlacementFrontend", backbone: Qwen3VLTextModel) -> None:
        super().__init__()
        self.auto_model = backbone

    def tokenize(
        self: "_PlacementFrontend", texts: list[str], **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.ones((len(texts), 2), dtype=torch.long)}

    def forward(
        self: "_PlacementFrontend", features: dict[str, torch.Tensor], **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        # Meta stands in for Spyre in this placement test; numerical parity is
        # tested separately. The real adapter also returns embeddings on CPU.
        return {"sentence_embedding": torch.ones((features["input_ids"].shape[0], 4))}


@pytest.mark.parametrize(
    "resident,device",
    [
        ("meta", None),
        ("meta", "meta"),
        ("meta", torch.device("meta")),
        ("cpu", "cpu:0"),
    ],
)
def test_repeated_encode_preserves_mixed_placement(
    monkeypatch: pytest.MonkeyPatch, resident: str, device: str | torch.device | None
) -> None:
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    monkeypatch.setattr(torch, "compile", _eager)
    backbone = Qwen3VLTextModel(_config().text_config).eval()
    hf_qwen3_vl_embedding.prepare_for_spyre(backbone)
    model = SentenceTransformer(
        modules=[_PlacementFrontend(backbone)], backend="spyre", device="cpu"
    )
    backbone.layers.to(resident)
    with forbid_model_device_moves(model):
        for _ in range(2):
            output: torch.Tensor = model.encode(
                ["hello", "world"], device=device, convert_to_tensor=True
            )
            torch.testing.assert_close(output, torch.ones((2, 4)))
            assert backbone.embed_tokens.weight.device.type == "cpu"
            assert backbone.layers[0].self_attn.q_proj.weight.device.type == resident


def test_init_preserves_cpu_helper_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    monkeypatch.setattr(torch, "compile", _eager)
    backbone = Qwen3VLTextModel(_config().text_config).eval()
    hf_qwen3_vl_embedding.prepare_for_spyre(backbone)
    buffers = torch.nn.Module()
    buffers.register_buffer("mask", torch.tensor([True, False]), persistent=False)
    buffers.register_buffer("offset", torch.tensor([16777217], dtype=torch.int64))
    buffers.register_buffer("count", torch.tensor([3], dtype=torch.int32))
    buffers.register_buffer("scale", torch.tensor([0.1234567]), persistent=False)
    backbone.embed_tokens.add_module("buffers_to_preserve", buffers)
    expected: dict[str, torch.Tensor] = {
        name: buffer.clone() for name, buffer in backbone.embed_tokens.named_buffers()
    }
    head = torch.nn.Linear(4, 4)
    head.register_buffer("scale", torch.tensor(0.1234567))
    model = SentenceTransformer(
        modules=[_PlacementFrontend(backbone), head], backend="spyre", device="meta"
    )
    # Meta represents the accelerator: no CPU helper may pass through it.
    model.to("meta", dtype=torch.bfloat16)
    assert backbone.layers[0].self_attn.q_proj.weight.device.type == "meta"
    assert backbone.embed_tokens.weight.device.type == "cpu"
    assert backbone.embed_tokens.weight.dtype == torch.bfloat16
    assert head.weight.device.type == "cpu"
    assert head.weight.dtype == torch.bfloat16
    torch.testing.assert_close(head.scale, torch.tensor(0.1234567), rtol=0, atol=0)
    for name, buffer in backbone.embed_tokens.named_buffers():
        assert buffer.device.type == "cpu"
        torch.testing.assert_close(buffer, expected[name], rtol=0, atol=0)
    assert "mask" not in buffers.state_dict()
    assert "scale" not in buffers.state_dict()


@pytest.mark.parametrize("device", ["cpu", "meta:1", "cuda:0"])
def test_encode_rejects_conflicting_device(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    monkeypatch.setattr(torch, "compile", _eager)
    backbone = Qwen3VLTextModel(_config().text_config).eval()
    hf_qwen3_vl_embedding.prepare_for_spyre(backbone)
    model = SentenceTransformer(
        modules=[_PlacementFrontend(backbone)], backend="spyre", device="cpu"
    )
    backbone.layers.to("meta")
    with (
        forbid_model_device_moves(model),
        pytest.raises(ValueError, match="cannot relocate"),
    ):
        model.encode(["hello"], device=device)


@pytest.mark.parametrize("backend_enabled,opt_in", [(False, True), (True, False)])
def test_inference_placement_without_opt_in_uses_st(
    monkeypatch: pytest.MonkeyPatch, backend_enabled: bool, opt_in: bool
) -> None:
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    monkeypatch.setattr(torch, "compile", _eager)
    backbone = Qwen3VLTextModel(_config().text_config).eval()
    if opt_in:
        hf_qwen3_vl_embedding.prepare_for_spyre(backbone)
    model = SentenceTransformer(modules=[_PlacementFrontend(backbone)], device="cpu")
    setattr(model, "_spyre_backend", backend_enabled)
    # Stock ST must still honor relocation for models outside the opt-in.
    assert model._resolve_inference_device("meta") == torch.device("meta")
    assert all(parameter.device.type == "meta" for parameter in model.parameters())


@pytest.mark.parametrize("backend_enabled", [False, True])
def test_legacy_cpu_helper_restoration(backend_enabled: bool) -> None:
    """Adapters without mixed-placement opt-in retain the CPU buffer repair."""
    from sentence_transformers import SentenceTransformer

    import hf_adapters.st_backend  # noqa: F401

    backbone = Qwen3VLTextModel(_config().text_config).eval()
    setattr(backbone, "_spyre_cpu_submodules", ["embed_tokens"])
    # Simulate a legacy adapter's integer buffer cast during a Spyre move.
    backbone.embed_tokens.register_buffer("position_ids", torch.arange(2).float())
    model = SentenceTransformer(modules=[_PlacementFrontend(backbone)], device="cpu")
    setattr(model, "_spyre_backend", backend_enabled)
    model({"input_ids": torch.ones((1, 2), dtype=torch.long)})
    expected_dtype = torch.long if backend_enabled else torch.float32
    assert backbone.embed_tokens.position_ids.dtype == expected_dtype
