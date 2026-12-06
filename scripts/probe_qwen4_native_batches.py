# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Report native Qwen4 batch/padding effects for checkpoint parity triage."""

import json

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
)

from hf_adapters import hf_qwen4_moe
from hf_adapters.hf_common import encode_prompts, load_tokenizer_common, text_config


@torch.no_grad()
def main() -> None:
    path = "Qwen/Qwen4-35B-A3B"
    prompts = ["The capital of France is", "The chemical formula for water is"]
    tokenizer = load_tokenizer_common(path, adapter_module=hf_qwen4_moe)
    model: Qwen4MoeForCausalLM | Qwen4MoeForConditionalGeneration = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cpu",
            attn_implementation="sdpa",
            use_kernels=False,
        ).eval()
    )
    config = text_config(model.config)
    eos_spec: int | list[int] = config.eos_token_id
    eos: int = eos_spec[0] if isinstance(eos_spec, list) else eos_spec
    for label, batch, padded in (
        ("first alone", prompts[:1], False),
        ("second alone", prompts[1:], False),
        ("native batch", prompts, False),
        ("native batch padded to 64", prompts, True),
    ):
        encoded: dict[str, torch.Tensor] = encode_prompts(
            tokenizer,
            batch,
            padding_side="left",
            chat_template_kwargs={"enable_thinking": False},
        )
        # Match the adapter's empty lexical history at invalid positions.
        encoded["input_ids"] = encoded["input_ids"].masked_fill(
            encoded["attention_mask"] == 0, eos
        )
        if padded:
            padding: int = 64 - encoded["input_ids"].shape[1]
            encoded["input_ids"] = F.pad(encoded["input_ids"], (padding, 0), value=eos)
            encoded["attention_mask"] = F.pad(
                encoded["attention_mask"], (padding, 0), value=0
            )
        sequences = model.generate(**encoded, max_new_tokens=8, do_sample=False)
        assert isinstance(sequences, torch.Tensor)
        generated: torch.Tensor = sequences[:, encoded["input_ids"].shape[1] :]
        print(
            json.dumps(
                {
                    "mode": label,
                    "tokens": generated.tolist(),
                    "text": tokenizer.batch_decode(generated, skip_special_tokens=True),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
