# Copyright 2026 The Torch-Spyre Authors.
# SPDX-License-Identifier: Apache-2.0

"""FP8 checkpoints under tensor parallelism on Spyre; run with torchrun -m pytest.

    SPYRE_DEVICES=0,1 torchrun --nproc-per-node=2 -m pytest -q tests/spyre/test_tp_fp8_spyre.py

A tiny Qwen3 is saved as FP8 in each scale layout (block, per-channel,
per-tensor) and loaded with ``tp_plan="auto"`` in both FP8 modes. Greedy tokens
and logits must match stock HF on the host running the same dequantized
weights. In ``weight_only`` each rank must hold its own shard as FP8 bytes on
the card, with the matching slice of the scales.
"""

import copy
import json
import math
import os
import tempfile
from typing import Any

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from hf_adapters.auto_spyre_model import AutoSpyreModelForCausalLM
from hf_adapters.quantization import SpyreFP8Linear

if int(os.environ.get("WORLD_SIZE", "1")) != 2:
    pytest.skip("requires exactly two torchrun ranks", allow_module_level=True)

_FP8 = torch.float8_e4m3fn
_FP8_MAX = torch.finfo(_FP8).max
_BLOCK = 128
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")
# Column-parallel layers keep half the out-features per rank, row-parallel
# layers half the in-features.
_ROWWISE = ("o_proj", "down_proj")
# bf16 logits of magnitude ~1-10: Spyre vs host rounding stays well below this.
_LOGIT_ATOL = 0.1


def _quantize(w: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax FP8 quantization: (FP8 weight, float scale) in checkpoint layout."""
    w32 = w.float()
    if layout == "tensor":
        scale = (w32.abs().amax().clamp(min=1e-12) / _FP8_MAX).reshape(1)
        q = w32 / scale
    elif layout == "channel":
        scale = w32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / _FP8_MAX
        q = w32 / scale
    else:
        out_f, in_f = w32.shape
        tiles = w32.reshape(out_f // _BLOCK, _BLOCK, in_f // _BLOCK, _BLOCK)
        scale = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12) / _FP8_MAX
        q = (tiles / scale[:, None, :, None]).reshape(out_f, in_f)
    return q.clamp(-_FP8_MAX, _FP8_MAX).to(_FP8), scale.to(torch.bfloat16)


def _dequantize(q: torch.Tensor, scale: torch.Tensor, layout: str) -> torch.Tensor:
    """Transformers' load-time order: FP8 -> float32 x float32 scale."""
    q32, s32 = q.float(), scale.float()
    if layout != "block":
        return q32 * s32
    out_f, in_f = q32.shape
    tiles = q32.reshape(out_f // _BLOCK, _BLOCK, in_f // _BLOCK, _BLOCK)
    return (tiles * s32[:, None, :, None]).reshape(out_f, in_f)


def _quantization_config(layout: str) -> dict[str, Any]:
    if layout == "block":
        return {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [_BLOCK, _BLOCK],
        }
    act = {"strategy": "token", "dynamic": True}
    if layout == "tensor":
        act = {"strategy": "tensor", "dynamic": False}
    group = {
        "input_activations": {"num_bits": 8, "symmetric": True, "type": "float"} | act,
        "output_activations": None,
        "targets": ["Linear"],
        "weights": {
            "dynamic": False,
            "num_bits": 8,
            "strategy": layout,
            "symmetric": True,
            "type": "float",
        },
    }
    return {
        "config_groups": {"group_0": group},
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def _write_checkpoint(path: str, layout: str) -> Qwen3ForCausalLM:
    """Save an FP8 Qwen3; return the host bf16 model holding its dequantized weights.

    Every TP shard is a multiple of 128 (block scales never split), and the
    checkpoint stores ``lm_head`` next to its tied ``embed_tokens``, as real
    FP8 exports do.
    """
    torch.manual_seed(522)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        eos_token_id=None,
        pad_token_id=0,
        bos_token_id=1,
    )
    reference = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in reference.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.08)  # separate the greedy tokens
    reference.config.save_pretrained(path)
    state: dict[str, torch.Tensor] = {}
    suffix = "weight_scale_inv" if layout == "block" else "weight_scale"
    with torch.no_grad():
        for name, tensor in reference.state_dict().items():
            module = name.removesuffix(".weight").rsplit(".", 1)[-1]
            if ".layers." in name and module in _PROJECTIONS + _MLP:
                q, scale = _quantize(tensor, layout)
                state[name] = q.contiguous()
                state[name.removesuffix("weight") + suffix] = scale.contiguous()
                if layout == "tensor":
                    state[name.removesuffix("weight") + "input_scale"] = torch.ones(
                        1, dtype=torch.bfloat16
                    )
                tensor.copy_(_dequantize(q, scale, layout).to(tensor.dtype))
            else:
                state[name] = tensor.contiguous().clone()
    state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    cfg_file = os.path.join(path, "config.json")
    with open(cfg_file) as f:
        cfg = json.load(f)
    cfg["quantization_config"] = copy.deepcopy(_quantization_config(layout))
    with open(cfg_file, "w") as f:
        json.dump(cfg, f, indent=2)
    return reference


def _check_rank_shards(model: Any, layout: str) -> None:
    world, rank = dist.get_world_size(), dist.get_rank()
    layers = {
        name.rsplit(".", 1)[-1]: module
        for name, module in model.named_modules()
        if isinstance(module, SpyreFP8Linear) and ".layers.0." in name
    }
    assert set(layers) == set(_PROJECTIONS + _MLP)
    full = {
        "q_proj": (512, 512),
        "k_proj": (256, 512),
        "v_proj": (256, 512),
        "o_proj": (512, 512),
        "gate_proj": (512, 512),
        "up_proj": (512, 512),
        "down_proj": (512, 512),
    }
    for name, layer in layers.items():
        out_f, in_f = full[name]
        if name in _ROWWISE:
            in_f //= world
        else:
            out_f //= world
        assert (layer.out_features, layer.in_features) == (out_f, in_f), name
        assert layer.qweight.device.type == "spyre", name
        assert layer.fp8_weight().dtype == _FP8, name
        assert layer.qweight.numel() == out_f * in_f, name
        # On the card the scale is stored transposed like the weight; a block
        # grid is expanded to one row per input column: [in, ceil(out / 128)].
        scale_numel = {
            "tensor": 1,
            "channel": out_f,
            "block": in_f * math.ceil(out_f / _BLOCK),
        }[layout]
        assert layer.weight_scale.numel() == scale_numel, (name, rank)


@pytest.mark.usefixtures("spyre_tp_group")
@pytest.mark.parametrize("fp8_mode", ["dequantize", "weight_only"])
@pytest.mark.parametrize("layout", ["block", "channel", "tensor"])
def test_tp_fp8_checkpoint_generation(layout: str, fp8_mode: str) -> None:
    if layout != "block":
        pytest.importorskip("compressed_tensors")
    torch.set_num_threads(2)
    ids = torch.tensor([[1, 3, 5, 7], [1, 4, 6, 8]])
    kwargs: dict[str, Any] = {
        "max_new_tokens": 3,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    # HF saves only on rank zero; keep the checkpoint until every rank loaded.
    with tempfile.TemporaryDirectory(prefix=f"hf-tp-fp8-{layout}-") as local:
        paths = [local]
        dist.broadcast_object_list(paths, src=0)
        checkpoint = paths[0]
        reference = (
            _write_checkpoint(checkpoint, layout) if dist.get_rank() == 0 else None
        )
        dist.barrier()
        model = AutoSpyreModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, tp_plan="auto", fp8_mode=fp8_mode
        )
        dist.barrier()
    if fp8_mode == "weight_only":
        _check_rank_shards(model, layout)
    else:
        assert not any(
            isinstance(m, SpyreFP8Linear) for m in model.modules()
        ), "dequantize mode must not keep FP8 layers"
        assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    with torch.no_grad():
        actual = model.generate(ids, **kwargs)
    sequences = actual.sequences.cpu()
    logits = torch.stack([step.cpu().float() for step in actual.logits])
    assert torch.isfinite(logits).all()
    # Ranks must agree; rank zero checks against the host reference.
    gathered = [torch.empty_like(sequences) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, sequences)
    for other in gathered[1:]:
        torch.testing.assert_close(other, gathered[0])
    if reference is not None:
        with torch.no_grad():
            expected = reference.generate(ids, **kwargs)
        want = torch.stack([step.float() for step in expected.logits])
        prompt = ids.shape[1]
        for row in range(ids.shape[0]):
            for step in range(want.shape[0]):
                got_logits, want_logits = logits[step, row], want[step, row]
                torch.testing.assert_close(
                    got_logits,
                    want_logits,
                    atol=_LOGIT_ATOL,
                    rtol=0.05,
                    msg=f"{layout}/{fp8_mode}: row {row} logits differ at step {step}",
                )
                got_token = int(sequences[row, prompt + step])
                want_token = int(expected.sequences[row, prompt + step])
                if got_token == want_token:
                    continue
                # bf16 rounding may flip a near-tie; the two greedy paths are
                # not comparable after that step.
                top2 = want_logits.topk(2).values
                gap = float(top2[0] - top2[1])
                assert gap < 2 * _LOGIT_ATOL, (
                    f"{layout}/{fp8_mode}: row {row} step {step} picked "
                    f"{got_token} over {want_token} with a top-2 gap of {gap:.3f}"
                )
                print(
                    f"near-tie: {layout}/{fp8_mode} row {row} step {step} gap {gap:.4f}"
                )
                break
