"""Verify first-token timings from the shared generate loop without Spyre."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import LlamaConfig, LlamaForCausalLM

from hf_adapters import bench_spec, hf_common


@pytest.mark.parametrize("batch_size", [1, 2])
@torch.no_grad()
def test_full_model_pairs_ttft_with_each_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    result_path = tmp_path / "result.json"
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "phase": "full_model",
                "warmup": 1,
                "iters": 2,
                "max_new_tokens": 2,
                "result_file": str(result_path),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(bench_spec.ENV_VAR, str(spec_path))
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=6,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            pad_token_id=5,
            eos_token_id=None,
        )
    ).eval()
    clock = 0.0
    forward_durations = iter((0.040, 0.060, 0.010, 0.030, 0.020, 0.050))

    def perf_counter() -> float:
        return clock

    def forward(
        _model: LlamaForCausalLM,
        input_ids: torch.Tensor,
        *_args: object,
        **_kwargs: object,
    ) -> torch.Tensor:
        nonlocal clock
        clock += next(forward_durations)
        return torch.arange(6, dtype=torch.float32).expand(*input_ids.shape, -1)

    monkeypatch.setattr(bench_spec, "time", SimpleNamespace(perf_counter=perf_counter))
    prompt = torch.tensor([[1, 2, 3]] * batch_size)
    sequences = hf_common.generate(forward, model, prompt, do_sample=False)
    assert isinstance(sequences, torch.Tensor)
    assert sequences.tolist() == [[1, 2, 3, 5, 5]] * batch_size
    assert next(forward_durations, None) is None

    result: dict[str, object] = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["samples_ms"] == pytest.approx([40, 70])
    stages = result["stages"]
    ttft = result["ttft"]
    assert isinstance(stages, dict) and isinstance(ttft, dict)
    assert ttft == stages["measured"]["ttft"]
    assert ttft["samples_ms"] == pytest.approx([10, 20])
    assert ttft["median_ms"] == pytest.approx(15)
    assert stages["warmup"]["ttft"]["samples_ms"] == pytest.approx([40])


def test_missing_ttft_cannot_be_reported_as_a_complete_request(tmp_path: Path) -> None:
    spec = bench_spec.BenchSpec(
        phase="full_model",
        warmup=0,
        iters=1,
        max_new_tokens=1,
        trace_dir=None,
        profile_memory=False,
        result_file=tmp_path / "result.json",
    )

    def call() -> None:
        return None

    recorder = bench_spec.Recorder(spec)
    recorder.time_call(call, 0)
    recorder.close()
    with pytest.raises(bench_spec.BenchSpecError, match="planned 1 measured TTFT"):
        recorder.validate()
