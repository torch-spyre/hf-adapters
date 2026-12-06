# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compile Qwen4 hybrid text generation on real Spyre with small stock weights."""

import copy
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch_spyre  # noqa: F401

from hf_adapters import _qwen3_5_gdn, hf_common, hf_qwen4_moe
from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from tests._qwen4_gdn_probes import gdn_probe_graph
from tests._qwen4_helpers import qwen4_model, run_qwen4_chunks


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _cpu_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cpu()
    return value


def _check_stage_output(actual: Any, expected: Any, stage: str) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for index, (got, wanted) in enumerate(zip(actual, expected, strict=True)):
            _check_stage_output(got, wanted, f"{stage}[{index}]")
        return
    assert isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
    if stage.endswith(".token[2]"):
        actual = _qwen3_5_gdn.join_hilo(
            *actual.cpu().reshape(2, -1, *actual.shape[-2:])
        )
        expected = _qwen3_5_gdn.join_hilo(
            *expected.reshape(2, -1, *expected.shape[-2:])
        )
    maximum = expected.float().abs().max().item()

    def failure_message(message: str) -> str:
        return f"Qwen4 device stage {stage}: {message}"

    torch.testing.assert_close(
        actual.cpu(),
        expected,
        atol=max(1e-6, 0.02 * maximum),
        rtol=0.02,
        msg=failure_message,
    )


def _checked_stage(
    actual: Callable[..., Any], expected: Callable[..., Any], stage: str
) -> Callable[..., Any]:
    def checked(*args: Any, **kwargs: Any) -> Any:
        got: Any = actual(*args, **kwargs)
        wanted: Any = expected(*(_cpu_value(value) for value in args), **kwargs)
        try:
            _check_stage_output(got, wanted, stage)
        except AssertionError:
            if stage.endswith(".token"):
                inputs: tuple[Any, ...] = tuple(_cpu_value(value) for value in args)
                alternative: Any = expected(
                    *inputs, **{**kwargs, "gate_activation": "silu"}
                )
                for name, candidate in (("sigmoid", wanted), ("silu", alternative)):
                    error: torch.Tensor = (
                        got[0].cpu().float() - candidate[0].float()
                    ).abs()
                    print(
                        f"{stage} {name}: max={error.max().item()}, mean={error.mean().item()}",
                        flush=True,
                    )
                directory = Path("results/qwen4-validation")
                directory.mkdir(parents=True, exist_ok=True)
                probe: Callable[..., Any] = torch.compile(
                    gdn_probe_graph, dynamic=False, fullgraph=True
                )
                probe_actual: Any = probe(*args, **kwargs)
                probe_expected: Any = gdn_probe_graph(*inputs, **kwargs)
                for name, actual_part, expected_part in zip(
                    (
                        "q",
                        "k",
                        "core*1024",
                        "normalized",
                        "gate",
                        "y",
                        "state_hi",
                        "state_lo",
                    ),
                    probe_actual,
                    probe_expected,
                    strict=True,
                ):
                    error = (actual_part.cpu().float() - expected_part.float()).abs()
                    print(
                        f"probe {name}: max={error.max().item()}, expected_max={expected_part.abs().max().item()}",
                        flush=True,
                    )
                torch.save(
                    {
                        "probe_actual": tuple(
                            _cpu_value(value) for value in probe_actual
                        ),
                        "probe_expected": probe_expected,
                        "args": inputs,
                        "kwargs": kwargs,
                        "actual": tuple(_cpu_value(value) for value in got),
                    },
                    directory / "gdn-stage-failure.pt",
                )
            raise
        return got

    return checked


@torch.no_grad()
def test_device_stage_lowering_spyre(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check compiled stages with identical inputs, before drift can accumulate."""
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    with monkeypatch.context() as context:
        context.setattr(hf_common, "DEVICE", "cpu")
        context.setattr(torch, "compile", _eager)
        hf_qwen4_moe.prepare_for_spyre(reference)
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual_blocks: list[hf_qwen4_moe.Stages] = getattr(
        adapted, "_spyre_compiled_blocks"
    )
    expected_blocks: list[hf_qwen4_moe.Stages] = getattr(
        reference, "_spyre_compiled_blocks"
    )
    for index, (actual, expected) in enumerate(
        zip(actual_blocks, expected_blocks, strict=True)
    ):
        for name, function in actual.items():
            actual[name] = _checked_stage(function, expected[name], f"{index}.{name}")
    for name in (
        "_spyre_expand_streams",
        "_spyre_add_ple",
        "_spyre_final_hc_norm",
        "_spyre_compiled_norm",
    ):
        setattr(
            adapted,
            name,
            _checked_stage(getattr(adapted, name), getattr(reference, name), name),
        )
    ids = torch.randint(3, 128, (2, 129))
    validity = torch.ones_like(ids, dtype=torch.bool)
    run_qwen4_chunks(adapted, ids, validity, [64, 64, 1], device=hf_common.DEVICE)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_hybrid_chunks_and_decode_spyre(padded: bool) -> None:
    reference = qwen4_model(torch.float16)
    adapted = copy.deepcopy(reference)
    ids = torch.randint(3, 128, (2 if padded else 1, 131))
    ids[:, 63] = 2
    validity = torch.ones_like(ids, dtype=torch.bool)
    if padded:
        validity[0, :7] = False
        validity[1, :11] = False
    positions = (validity.long().cumsum(1) - 1).clamp_min(0)
    # The native reference must run before preparation changes model modules.
    expected = reference(
        input_ids=ids,
        attention_mask=validity.long(),
        position_ids=positions,
        use_cache=False,
    ).logits
    hf_common.move_model_to_spyre(adapted, hf_qwen4_moe, torch.float16)
    actual, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    )
    assert cosine[validity].min().item() > 0.99
    torch.testing.assert_close(
        actual.argmax(-1)[validity], expected.argmax(-1)[validity]
    )
    repeated, _, _ = run_qwen4_chunks(
        adapted, ids, validity, [64, 64, 1, 1, 1], device=hf_common.DEVICE
    )
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)


@pytest.mark.usefixtures("spyre_tp_group")
@torch.no_grad()
def test_tp_generation_spyre() -> None:
    reference = qwen4_model(torch.float16)
    ids = torch.tensor([[4, 5, 6, 7, 8], [9, 10, 11, 12, 13]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    expected = reference.generate(input_ids=ids, **kwargs)
    with tempfile.TemporaryDirectory(prefix="qwen4-tp-") as local_checkpoint:
        paths = [local_checkpoint]
        dist.broadcast_object_list(paths, src=0)
        if dist.get_rank() == 0:
            reference.save_pretrained(paths[0])
        dist.barrier()
        loaded: Any = AutoSpyreModelForCausalLM.from_pretrained(
            paths[0], dtype=torch.float16, tp_plan="auto"
        )
        dist.barrier()
    actual = loaded.generate(input_ids=ids, **kwargs)
    torch.testing.assert_close(actual.sequences.cpu(), expected.sequences)
    for got, wanted in zip(actual.logits, expected.logits):
        assert torch.isfinite(got.cpu()).all()
        cosine = torch.nn.functional.cosine_similarity(
            got.cpu().float(), wanted.float(), dim=-1
        )
        assert cosine.min().item() > 0.99
