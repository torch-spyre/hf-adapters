"""Validate the paired full-model sample contract from the HF adapter recorder."""

import json
import math
from pathlib import Path

MEASUREMENT = "bench_spec"
WARMUPS = 2
REQUESTS = 20
SHAPES: tuple[tuple[int, int], ...] = ((1, 128), (1, 512), (1, 1024), (4, 512))
OUTPUTS: tuple[tuple[str, int], ...] = (("prefill", 1), ("full_model", 32))


def benchmark_cases() -> list[str]:
    return [
        f"{mode} {batch} {prompt} {budget}"
        for batch, prompt in SHAPES
        for mode, budget in OUTPUTS
    ]


def parse_config(config: str) -> tuple[int, int, int]:
    parts = config.split()
    if len(parts) != 3 or any(not part.isdecimal() for part in parts):
        raise ValueError(f"Expected batch, prompt length and output budget: {config!r}")
    batch, prompt, budget = map(int, parts)
    if (batch, prompt) not in SHAPES or budget not in {tokens for _, tokens in OUTPUTS}:
        raise ValueError(f"Unsupported native benchmark shape: {config!r}")
    return batch, prompt, budget


def read_samples(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != REQUESTS:
        raise ValueError(f"Expected {REQUESTS} measured samples")
    samples: list[float] = []
    for sample in value:
        if (
            not isinstance(sample, (int, float))
            or isinstance(sample, bool)
            or not math.isfinite(sample)
            or sample <= 0
        ):
            raise ValueError("Invalid measured sample")
        samples.append(float(sample))
    return samples


def read_result(path: Path, output_tokens: int) -> tuple[list[float], list[float]]:
    result: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or (
        result.get("phase"),
        result.get("warmup"),
        result.get("iters"),
        result.get("tokens_per_call"),
        result.get("eos_disabled"),
    ) != ("full_model", WARMUPS, REQUESTS, output_tokens, True):
        raise ValueError(
            "Result does not match the native full-model benchmark settings"
        )
    ttft = result.get("ttft")
    if not isinstance(ttft, dict):
        raise ValueError("Native full-model result is missing paired TTFT")
    wall_samples = read_samples(result.get("samples_ms"))
    ttft_samples = read_samples(ttft.get("samples_ms"))
    if any(
        first > total for first, total in zip(ttft_samples, wall_samples, strict=True)
    ):
        raise ValueError("TTFT exceeds the total latency of its paired request")
    return wall_samples, ttft_samples


if __name__ == "__main__":
    print("\n".join(benchmark_cases()))
