# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real CPU checkpoint placement and native numerical parity on two ranks."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

import tests.conftest  # noqa: F401, E402
from hf_adapters import hf_common, hf_qwen4_moe
from tests._qwen4_helpers import qwen4_model


def check_qwen4(root: Path) -> None:
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    reference = qwen4_model()
    if rank == 0:
        reference.save_pretrained(root)
    dist.barrier()
    ids = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]])
    with torch.no_grad():
        expected = reference(ids, use_cache=False).logits
    loaded = hf_common.load_model_common(
        root, hf_qwen4_moe, torch.float32, AutoModelForCausalLM, tp_plan="auto"
    )
    for layer, original in zip(loaded.model.layers, reference.model.layers):
        assert layer.mlp.experts.gate_up_proj.shape == (4, 128, 128)
        assert layer.mlp.experts.down_proj.shape == (4, 128, 64)
        assert layer.mlp.gate.weight.device.type == "cpu"
        if layer.ple is not None:
            torch.testing.assert_close(
                layer.ple.ple_embedding.ngram_embedding.weight,
                original.ple.ple_embedding.ngram_embedding.weight,
            )
        if layer.layer_type == "indexed_attention":
            assert (
                layer.self_attn.indexer.index_qk_proj.weight.shape
                == original.self_attn.indexer.index_qk_proj.weight.shape
            )
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(ids, use_cache=False).logits, expected, atol=2e-6, rtol=2e-5
        )
    print(f"Qwen4 TP2 rank {rank}: placement and numerical parity passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    # Force this CPU lane even on hosts with an available MPS accelerator.
    with patch("torch._C._get_accelerator", return_value=torch.device("cpu")):
        check_qwen4(Path(sys.argv[1]))
