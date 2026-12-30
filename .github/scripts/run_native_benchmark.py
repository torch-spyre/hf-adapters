#!/usr/bin/env python3
"""Run one unprofiled benchmark case through hf-adapters on Spyre."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from statistics import median

from native_benchmark import REQUESTS, WARMUPS, parse_config, read_result

_PROMPT = "The capital of France is Paris. The capital of Germany is Berlin. "


def run(checkpoint: str, config: str, directory: Path) -> str:
    batch_size, prompt_tokens, output_tokens = parse_config(config)

    import torch
    import yaml
    from transformers import AutoTokenizer

    from hf_adapters import AutoSpyreModelForCausalLM, bench_spec

    directory.mkdir(parents=True, exist_ok=True)
    result_path = (directory / "result.json").resolve()
    pending = result_path.with_name(".result.pending.json")
    spec_path = (directory / "spec.yaml").resolve()
    if result_path.exists():
        raise ValueError(f"Result already exists: {result_path}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokens: list[int] = tokenizer.encode(
        _PROMPT * 160, truncation=True, max_length=prompt_tokens
    )
    if len(tokens) != prompt_tokens:
        raise ValueError(f"Expected {prompt_tokens} prompt tokens, found {len(tokens)}")
    inputs = torch.tensor([tokens] * batch_size, dtype=torch.long)
    model = AutoSpyreModelForCausalLM.from_pretrained(checkpoint).eval()
    metadata: dict[str, object] = {
        "checkpoint": checkpoint,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None),
        "batch": batch_size,
        "prompt_tokens": len(tokens),
        "max_new_tokens": output_tokens,
        "dtype": str(next(model.parameters()).dtype),
        "torch": version("torch"),
        "torch_spyre": version("torch-spyre"),
        "transformers": version("transformers"),
    }
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    spec_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "phase": "full_model",
                "warmup": WARMUPS,
                "iters": REQUESTS,
                "max_new_tokens": output_tokens,
                "result_file": str(pending),
            }
        ),
        encoding="utf-8",
    )
    os.environ[bench_spec.ENV_VAR] = str(spec_path)
    with torch.inference_mode():
        output = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            do_sample=False,
            return_dict_in_generate=False,
        )
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != (
        batch_size,
        prompt_tokens + output_tokens,
    ):
        raise ValueError(f"Generation did not return {output_tokens} output tokens")
    wall, ttft = read_result(pending, output_tokens)
    pending.replace(result_path)
    token_label = "token" if output_tokens == 1 else "tokens"
    summary = (
        f"### {checkpoint} — {output_tokens} output {token_label}\n\n"
        f"Batch {batch_size}, {prompt_tokens} input tokens; {REQUESTS} requests "
        f"({WARMUPS} warmups excluded). "
        f"Median wall time: **{median(wall):,.3f} ms**.\n"
    )
    if output_tokens == 32:
        summary += f"Median TTFT from the same requests: **{median(ttft):,.3f} ms**.\n"
    return summary + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--config", required=True, help="Batch, prompt tokens and output tokens"
    )
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--summary-file", type=Path)
    args = parser.parse_args()
    summary = run(args.model, args.config, args.directory)
    if args.summary_file is not None:
        with args.summary_file.open("a", encoding="utf-8") as output:
            output.write(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
