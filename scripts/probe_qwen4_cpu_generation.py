# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Temporary native/adapter batch and activation-dtype checkpoint comparison."""

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase
from transformers.generation import GenerateDecoderOnlyOutput

from hf_adapters import _qwen3_5_gdn, hf_common, hf_qwen4_moe

PROMPTS = ["The capital of France is", "The chemical formula for water is"]


def _eager(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    return function


def _requested_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype


def _native_cast_step() -> Callable[..., tuple[torch.Tensor, ...]]:
    source = inspect.getsource(_qwen3_5_gdn.gdn_token_step)
    source = (
        source.replace(
            "act = _silu(acc)",
            "act = _silu(acc.to(act_dtype).to(f32)).to(act_dtype).to(f32)",
        )
        .replace(
            "beta = _sigmoid(b_rep).amax(-1, keepdim=True)",
            "beta = _sigmoid(b_rep).to(act_dtype).to(f32).amax(-1, keepdim=True)",
        )
        .replace(
            "y = (norm_weight * xf.to(act_dtype).to(f32) * gate).to(act_dtype)",
            "y = ((norm_weight.to(act_dtype) * xf.to(act_dtype)).to(f32) * gate).to(act_dtype)",
        )
    )
    namespace: dict[str, Any] = dict(vars(_qwen3_5_gdn))
    exec(source, namespace)
    function: Callable[..., tuple[torch.Tensor, ...]] = namespace["gdn_token_step"]
    return function


def _inputs(
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    padded: bool = False,
    zero_pad: bool = False,
) -> dict[str, torch.Tensor]:
    encoded: dict[str, torch.Tensor] = hf_common.encode_prompts(
        tokenizer,
        prompts,
        padding_side="left",
        chat_template_kwargs={"enable_thinking": False},
    )
    if padded:
        padding: int = 64 - encoded["input_ids"].shape[1]
        pad_id: int | None = 0 if zero_pad else tokenizer.pad_token_id
        assert pad_id is not None
        encoded["input_ids"] = F.pad(encoded["input_ids"], (padding, 0), value=pad_id)
        encoded["attention_mask"] = F.pad(encoded["attention_mask"], (padding, 0))
    return encoded


def _report(
    label: str,
    output: GenerateDecoderOnlyOutput,
    encoded: dict[str, torch.Tensor],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any]:
    generated: torch.Tensor = output.sequences[:, encoded["input_ids"].shape[1] :]
    logits: tuple[torch.Tensor, ...] | None = output.logits
    assert logits is not None
    top_two: list[dict[str, Any]] = []
    for step, values in enumerate(logits):
        scores, indices = values.float().topk(2, dim=-1)
        top_two.append(
            {
                "step": step,
                "tokens": indices.tolist(),
                "margin": (scores[:, 0] - scores[:, 1]).tolist(),
            }
        )
    record: dict[str, Any] = {
        "mode": label,
        "input_shape": list(encoded["input_ids"].shape),
        "tokens": generated.tolist(),
        "text": tokenizer.batch_decode(generated, skip_special_tokens=True),
        "top_two": top_two,
    }
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


@torch.no_grad()
def main() -> None:
    path = "Qwen/Qwen4-35B-A3B"
    hf_common.DEVICE = "cpu"
    print("CPU threads", torch.get_num_threads(), flush=True)
    tokenizer = hf_common.load_tokenizer_common(path, adapter_module=hf_qwen4_moe)
    model: Any = hf_common.load_model_common(path, hf_qwen4_moe, torch.bfloat16)
    cases: list[tuple[str, list[str], bool, bool]] = [
        ("first alone", PROMPTS[:1], False, False),
        ("second alone", PROMPTS[1:], False, False),
        ("left-padded batch", PROMPTS, False, False),
        ("batch padded to 64", PROMPTS, True, False),
        ("batch zero-padded to 64", PROMPTS, True, True),
        ("first alone padded to 64", PROMPTS[:1], True, False),
        ("second alone padded to 64", PROMPTS[1:], True, False),
    ]
    options: dict[str, Any] = {
        "max_new_tokens": 8,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    records: list[dict[str, Any]] = []
    for label, prompts, padded, zero_pad in cases:
        encoded = _inputs(tokenizer, prompts, padded, zero_pad)
        native: Any = model.generate(**encoded, **options)
        assert isinstance(native, GenerateDecoderOnlyOutput)
        records.append(_report(f"native {label}", native, encoded, tokenizer))
    original_compile: Any = torch.compile
    torch.compile = _eager
    try:
        hf_qwen4_moe.prepare_for_spyre(model)
    finally:
        torch.compile = original_compile
    hf_common.set_rope_dtype(model, torch.bfloat16)
    for flavor in ("fp16", "bf16", "bf16 native casts"):
        if flavor != "fp16":
            _qwen3_5_gdn.core_dtype = _requested_dtype
        if flavor == "bf16 native casts":
            _qwen3_5_gdn.gdn_token_step = _native_cast_step()
        for label, prompts, _, _ in cases[:3]:
            encoded = _inputs(tokenizer, prompts)
            adapted: Any = hf_common.generate(
                hf_qwen4_moe._run_forward, model, **encoded, **options
            )
            assert isinstance(adapted, GenerateDecoderOnlyOutput)
            records.append(
                _report(
                    f"adapter {flavor} core {label}",
                    adapted,
                    encoded,
                    tokenizer,
                )
            )
    directory = Path("results/qwen4-validation")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cpu-native-probe.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
