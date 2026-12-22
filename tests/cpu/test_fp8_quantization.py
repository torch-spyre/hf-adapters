# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FP8 checkpoints: scheme detection and dequantize-on-load (no network).

Part 1 checks ``hf_adapters.quantization`` against ``quantization_config``
dicts copied from real Hub checkpoints (Qwen/Qwen3-0.6B-FP8 and the RedHatAI
Llama-3.2-1B-Instruct FP8 / FP8-dynamic repos) plus unsupported methods.

Part 2 builds tiny random Llama / Qwen3 checkpoints, rewrites their linear
weights into each FP8 on-disk layout exactly as those repos store them, and
loads them through ``AutoSpyreModelForCausalLM`` on CPU:

- no float8 tensor or scale is left after loading (dequantized on load);
- the adapter's logits match stock HF loading the same FP8 checkpoint;
- the dequantized model stays close to the original bf16 one (FP8 error only).

The head_dim=64 Llama goes through ``pad_attention_heads`` (64 -> 128), so the
padding path sees dequantized weights too.

DEVICE='cpu' patching of ``hf_common`` happens once in ``tests/conftest.py``.
"""

import copy
import json
import sys
import warnings
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PretrainedConfig,
    Qwen3Config,
)

from tests.conftest import load_ref_model, resolve_adapter_module_for_test
from tests.cpu.conftest import _unwrap_compiled_blocks
from tests.cpu.test_adapter_cpu_accuracy import adapter_greedy_steps, hf_greedy_steps

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448

# --- quantization_config dicts as published on the Hub ---------------------

FINEGRAINED_BLOCK = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}


def _ct_group(weight_strategy: str, act_strategy: str, act_dynamic: bool) -> dict:
    return {
        "input_activations": {
            "dynamic": act_dynamic,
            "num_bits": 8,
            "strategy": act_strategy,
            "symmetric": True,
            "type": "float",
        },
        "output_activations": None,
        "targets": ["Linear"],
        "weights": {
            "dynamic": False,
            "num_bits": 8,
            "strategy": weight_strategy,
            "symmetric": True,
            "type": "float",
        },
    }


def _ct_config(group: dict) -> dict:
    return {
        "config_groups": {"group_0": group},
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


CT_CHANNEL_DYNAMIC = _ct_config(_ct_group("channel", "token", True))
CT_TENSOR_STATIC = _ct_config(_ct_group("tensor", "tensor", False))


def _config_with(qc: dict | None) -> PretrainedConfig:
    cfg = LlamaConfig()
    if qc is not None:
        cfg.quantization_config = copy.deepcopy(qc)
    return cfg


def _quant():
    return sys.modules["hf_adapters.quantization"]


def _unsupported_error():
    return sys.modules["hf_adapters.hf_common"].SpyreUnsupportedModelError


# --- Part 1: scheme detection ----------------------------------------------


@pytest.mark.parametrize(
    ("qc", "method", "granularity", "block_size", "activation", "ignore"),
    [
        (FINEGRAINED_BLOCK, "fp8", "block", (128, 128), "dynamic", ()),
        (
            CT_CHANNEL_DYNAMIC,
            "compressed-tensors",
            "channel",
            None,
            "dynamic",
            ("lm_head",),
        ),
        (
            CT_TENSOR_STATIC,
            "compressed-tensors",
            "tensor",
            None,
            "static",
            ("lm_head",),
        ),
    ],
    ids=["finegrained-block", "ct-channel-dynamic", "ct-tensor-static"],
)
def test_detect_fp8_scheme(qc, method, granularity, block_size, activation, ignore):
    import hf_adapters.quantization  # noqa: F401  (registers the module)

    scheme = _quant().detect_fp8_scheme(_config_with(qc))
    assert scheme is not None
    assert scheme.method == method
    assert scheme.fmt == "e4m3"
    assert scheme.granularity == granularity
    assert scheme.block_size == block_size
    assert scheme.activation == activation
    assert scheme.ignore == ignore


def test_unquantized_checkpoint_has_no_scheme():
    import hf_adapters.quantization  # noqa: F401

    assert _quant().detect_fp8_scheme(_config_with(None)) is None
    assert _quant().fp8_load_kwargs(_config_with(None)) == {}


def test_scheme_read_from_nested_text_config():
    import hf_adapters.quantization  # noqa: F401

    outer = PretrainedConfig()
    outer.text_config = _config_with(FINEGRAINED_BLOCK)
    scheme = _quant().detect_fp8_scheme(outer)
    assert scheme is not None and scheme.method == "fp8"


@pytest.mark.parametrize(
    "qc",
    [
        {"quant_method": "gptq", "bits": 4},
        {"quant_method": "awq", "bits": 4},
        {"quant_method": "bitsandbytes", "load_in_4bit": True},
        {"quant_method": "fbgemm_fp8"},
        {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        {**FINEGRAINED_BLOCK, "fmt": "e4m3fnuz"},
        _ct_config(
            {
                "targets": ["Linear"],
                "weights": {"type": "int", "num_bits": 4, "strategy": "group"},
            }
        ),
    ],
    ids=["gptq", "awq", "bnb", "fbgemm", "nvfp4", "fnuz", "ct-int4"],
)
def test_unsupported_quantization_is_rejected(qc):
    import hf_adapters.quantization  # noqa: F401

    with pytest.raises(_unsupported_error(), match="not supported on Spyre"):
        _quant().detect_fp8_scheme(_config_with(qc))


def test_mxfp4_loads_as_before():
    """gpt-oss MXFP4: Transformers dequantizes it on CPU; no FP8 handling."""
    import hf_adapters.quantization  # noqa: F401

    config = _config_with({"quant_method": "mxfp4", "modules_to_not_convert": []})
    assert _quant().detect_fp8_scheme(config) is None
    assert _quant().fp8_load_kwargs(config) == {}


def test_finegrained_kwargs_keep_checkpoint_ignore_list():
    """A fresh FineGrainedFP8Config would overwrite modules_to_not_convert."""
    import hf_adapters.quantization  # noqa: F401

    qc = {**FINEGRAINED_BLOCK, "modules_to_not_convert": ["lm_head", "mlp.gate"]}
    kwargs = _quant().fp8_load_kwargs(_config_with(qc))
    fp8_config = kwargs["quantization_config"]
    assert fp8_config.dequantize is True
    assert fp8_config.modules_to_not_convert == ["lm_head", "mlp.gate"]


def test_compressed_tensors_kwargs_request_dequantize():
    pytest.importorskip("compressed_tensors")
    import hf_adapters.quantization  # noqa: F401

    kwargs = _quant().fp8_load_kwargs(_config_with(CT_CHANNEL_DYNAMIC))
    assert kwargs["quantization_config"].dequantize is True


# --- Part 2: tiny checkpoints, dequantized on load --------------------------

_QUANTIZED_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def _quantize_block(w: torch.Tensor, block: int = 128):
    """FineGrainedFP8 layout: e4m3 weight + ``weight_scale_inv`` per block."""
    out_f, in_f = w.shape
    rb, cb = -(-out_f // block), -(-in_f // block)
    w32 = w.float()
    scale = torch.empty(rb, cb)
    q = torch.empty_like(w32)
    for i in range(rb):
        for j in range(cb):
            tile = w32[i * block : (i + 1) * block, j * block : (j + 1) * block]
            s = tile.abs().amax().clamp(min=1e-12) / FP8_MAX
            scale[i, j] = s
            q[i * block : (i + 1) * block, j * block : (j + 1) * block] = tile / s
    return {
        "weight": q.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
        "weight_scale_inv": scale.to(torch.bfloat16),
    }


def _quantize_channel(w: torch.Tensor):
    """compressed-tensors channel layout: e4m3 weight + ``weight_scale`` [out, 1]."""
    w32 = w.float()
    scale = w32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
    return {
        "weight": (w32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
        "weight_scale": scale.to(torch.bfloat16),
    }


def _quantize_tensor_static(w: torch.Tensor):
    """compressed-tensors tensor layout: scalar ``weight_scale`` + ``input_scale``."""
    w32 = w.float()
    scale = w32.abs().amax().clamp(min=1e-12) / FP8_MAX
    return {
        "weight": (w32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn),
        "weight_scale": scale.reshape(1).to(torch.bfloat16),
        "input_scale": torch.ones(1, dtype=torch.bfloat16),
    }


LAYOUTS = {
    "finegrained-block": (FINEGRAINED_BLOCK, _quantize_block),
    "ct-channel-dynamic": (CT_CHANNEL_DYNAMIC, _quantize_channel),
    "ct-tensor-static": (CT_TENSOR_STATIC, _quantize_tensor_static),
}

ARCHS = {
    # head_dim 128: no head padding
    "llama-hd128": lambda: LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=512,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    ),
    # head_dim 64: padded to 128 by pad_attention_heads
    "llama-hd64": lambda: LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    ),
    # Qwen3 has its own compiled block (Q/K norm)
    "qwen3-hd128": lambda: Qwen3Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=512,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    ),
}


def _write_fp8_checkpoint(tmp_path: Path, arch: str, layout: str) -> tuple[Path, Path]:
    """Save a random bf16 model, then an FP8 copy of it. Returns (bf16, fp8) dirs."""
    torch.manual_seed(0)
    config = ARCHS[arch]()
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    # Random init with std 0.02 makes every logit ~0; scale up so greedy
    # tokens are well separated and the comparison is meaningful.
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.08)
    bf16_dir = tmp_path / f"{arch}-bf16"
    model.save_pretrained(bf16_dir)

    qc, quantize = LAYOUTS[layout]
    fp8_dir = tmp_path / f"{arch}-{layout}"
    model.save_pretrained(fp8_dir)
    weights_file = fp8_dir / "model.safetensors"
    state = load_file(str(weights_file))
    quantized: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name.endswith(_QUANTIZED_SUFFIXES) and ".layers." in name:
            prefix = name[: -len("weight")]
            for key, value in quantize(tensor).items():
                quantized[prefix + key] = value.contiguous()
        else:
            quantized[name] = tensor
    save_file(quantized, str(weights_file), metadata={"format": "pt"})

    cfg_file = fp8_dir / "config.json"
    cfg = json.loads(cfg_file.read_text())
    cfg["quantization_config"] = copy.deepcopy(qc)
    cfg_file.write_text(json.dumps(cfg, indent=2))
    return bf16_dir, fp8_dir


# Top-1/top-2 logit gap (bf16 logits of magnitude ~1-10) below which two
# numerically equivalent paths may legitimately pick different tokens.
_TIE_TOLERANCE = 0.05


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0).item()


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("arch", list(ARCHS))
def test_fp8_checkpoint_dequantizes_on_load(tmp_path, arch, layout):
    if layout.startswith("ct-"):
        pytest.importorskip("compressed_tensors")
    import hf_adapters.quantization  # noqa: F401

    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    bf16_dir, fp8_dir = _write_fp8_checkpoint(tmp_path, arch, layout)
    input_ids = torch.tensor([[1, 17, 42, 99, 7, 256, 3, 64]])

    # References first: prepare_for_spyre may patch HF classes globally.
    adapter_mod = resolve_adapter_module_for_test(str(fp8_dir))
    original = load_ref_model(str(bf16_dir), adapter_mod)
    original_steps = hf_greedy_steps(original, input_ids)
    del original

    hf_fp8 = load_ref_model(str(fp8_dir), adapter_mod)
    assert all(p.dtype == torch.bfloat16 for p in hf_fp8.parameters())
    hf_steps = hf_greedy_steps(hf_fp8, input_ids)
    del hf_fp8

    model = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(str(fp8_dir))
    _unwrap_compiled_blocks(model)

    # Dequantized on load: no FP8 weights and no scale tensors remain.
    state = model.state_dict()
    assert not [k for k, v in state.items() if v.dtype == torch.float8_e4m3fn]
    assert not [
        k
        for k in state
        if k.endswith(("weight_scale", "weight_scale_inv", "input_scale"))
    ]

    adapter_steps = adapter_greedy_steps(adapter_mod._run_forward, model, input_ids)

    # Adapter == stock HF on the same (dequantized) FP8 checkpoint. A random
    # tiny model can produce exact bf16 ties; a token may differ only on a tie,
    # and the two greedy paths are not comparable after that step.
    for a, h in zip(adapter_steps, hf_steps):
        assert _cosine(a["logits"], h["logits"]) >= 0.999, f"step {h['step']}"
        if a["token"] != h["token"]:
            top2 = h["logits"].topk(2).values
            assert (top2[0] - top2[1]).item() <= _TIE_TOLERANCE, (
                f"step {h['step']}: adapter token {a['token']} != HF token "
                f"{h['token']} without a tie"
            )
            break

    # FP8 vs the original bf16 weights: only quantization error.
    assert _cosine(hf_steps[0]["logits"], original_steps[0]["logits"]) >= 0.98


# --- Part 3: fp8_mode="weight_only" keeps FP8 weights resident --------------

# Linears per decoder layer that the checkpoint stores as FP8.
_FP8_LINEARS_PER_LAYER = 7
# head_dim 64 models pad q/k/v/o (64 -> 128); the padding helpers move FP8
# bytes + scales exactly, so every projection stays FP8 there too.
_EXPECTED_FP8_PER_LAYER = {"llama-hd128": 7, "llama-hd64": 7, "qwen3-hd128": 7}


def _fp8_layers(model):
    fp8_cls = sys.modules["hf_adapters.quantization"].SpyreFP8Linear
    return [n for n, m in model.named_modules() if isinstance(m, fp8_cls)]


def _linear_weight_bytes(model):
    fp8_cls = sys.modules["hf_adapters.quantization"].SpyreFP8Linear
    total = 0
    for name, m in model.named_modules():
        if ".layers." not in f".{name}.":
            continue
        if isinstance(m, fp8_cls):
            total += m.qweight.numel() * m.qweight.element_size()
        elif isinstance(m, torch.nn.Linear):
            total += m.weight.numel() * m.weight.element_size()
    return total


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("arch", list(ARCHS))
def test_weight_only_matches_dequantize_exactly(tmp_path, arch, layout):
    if layout.startswith("ct-"):
        pytest.importorskip("compressed_tensors")
    import hf_adapters.quantization  # noqa: F401

    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    _, fp8_dir = _write_fp8_checkpoint(tmp_path, arch, layout)
    adapter_mod = resolve_adapter_module_for_test(str(fp8_dir))
    input_ids = torch.tensor([[1, 17, 42, 99, 7, 256, 3, 64]])

    def run(mode):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
                str(fp8_dir), fp8_mode=mode
            )
        _unwrap_compiled_blocks(model)
        steps = adapter_greedy_steps(adapter_mod._run_forward, model, input_ids)
        return model, steps

    dense_model, dense_steps = run("dequantize")
    fp8_model, fp8_steps = run("weight_only")

    assert _fp8_layers(dense_model) == []
    n_layers = fp8_model.config.num_hidden_layers
    assert len(_fp8_layers(fp8_model)) == _EXPECTED_FP8_PER_LAYER[arch] * n_layers
    assert fp8_model._spyre_fp8_converted == _FP8_LINEARS_PER_LAYER * n_layers

    # Same numbers: the FP8 layers dequantize to exactly the weights the
    # dequantize path loaded, and F.linear sees identical inputs.
    for d, f in zip(dense_steps, fp8_steps):
        assert d["token"] == f["token"]
        assert torch.equal(d["logits"], f["logits"]), f"step {d['step']}"

    # Resident decoder linear weights shrink (1 byte vs 2 for each FP8 layer).
    dense_bytes = _linear_weight_bytes(dense_model)
    fp8_bytes = _linear_weight_bytes(fp8_model)
    assert fp8_bytes == dense_bytes // 2


def test_weight_only_on_unquantized_checkpoint_is_a_no_op(tmp_path):
    import hf_adapters.quantization  # noqa: F401

    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    bf16_dir, _ = _write_fp8_checkpoint(tmp_path, "llama-hd128", "finegrained-block")
    model = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
        str(bf16_dir), fp8_mode="weight_only"
    )
    assert _fp8_layers(model) == []


def test_unknown_fp8_mode_is_rejected(tmp_path):
    import hf_adapters.quantization  # noqa: F401

    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    _, fp8_dir = _write_fp8_checkpoint(tmp_path, "llama-hd128", "finegrained-block")
    with pytest.raises(ValueError, match="fp8_mode must be one of"):
        auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
            str(fp8_dir), fp8_mode="fp8"
        )


def test_weight_only_rejects_direct_to_device(tmp_path):
    import hf_adapters.quantization  # noqa: F401

    load_model_common = sys.modules["hf_adapters.hf_common"].load_model_common
    _, fp8_dir = _write_fp8_checkpoint(tmp_path, "llama-hd128", "finegrained-block")
    with pytest.raises(ValueError, match="not supported with direct_to_device"):
        load_model_common(
            str(fp8_dir),
            None,
            torch.bfloat16,
            auto_model_cls=AutoModelForCausalLM,
            direct_to_device=True,
            fp8_mode="weight_only",
        )
