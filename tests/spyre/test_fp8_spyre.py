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

"""
FP8 checkpoints on Spyre: is the checkpoint really FP8, and how far do the
logits drift?

For every FP8 entry of the model registry (``"quant": "fp8"``):

- ``test_checkpoint_is_fp8`` (no device): the config declares an FP8 scheme,
  the safetensors weights are stored as 1-byte FP8 with a scale next to each,
  and the bf16 ``reference`` sibling is not FP8.
- ``test_fp8_drift_spyre`` runs three modes, prefill + 4 greedy decode steps:

  * ``bf16``        — the unquantized ``reference`` checkpoint (baseline).
  * ``dequantize``  — FP8 converted to bf16 at load; bf16 weights on the card.
  * ``weight_only`` — FP8 weights resident on the card, dequantized in-kernel.

  It asserts the weights on the card are what the mode promises (FP8 bytes
  for ``weight_only``, bf16 otherwise) and checks two drifts:

  * **device drift** — Spyre vs stock HF on CPU for the *same* checkpoint:
    per-step logit cosine >= ``DEVICE_COSINE``, KL(CPU || Spyre) of the
    next-token distributions <= ``DEVICE_KL``, and the same greedy token,
    except a near-tie (CPU logit gap < ``NEAR_TIE``) after which the
    sequences differ and the remaining steps are not compared.
  * **quantization drift** — Spyre FP8 prefill logits vs the bf16 reference
    on CPU: cosine >= ``FP8_VS_BF16_COSINE`` and KL(bf16 || FP8) <=
    ``FP8_VS_BF16_KL``. The CPU-only KL (stock HF FP8 vs bf16) is printed
    next to it, so quantization and device error can be told apart.

KL is in nats, on softmax(logits) in float64 over the shared vocabulary —
the distribution greedy and sampled decoding both draw from (temperature 1).

Usage (on Spyre pod)::

    pytest -s -vvv tests/spyre/test_fp8_spyre.py
    pytest -s -vvv tests/spyre/test_fp8_spyre.py -k "Qwen3-0.6B-FP8-dynamic and weight_only"
"""

from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from hf_adapters.auto_spyre_model import dtype_for_model_path
from hf_adapters.hf_common import load_model_common, move_model_to_spyre
from hf_adapters.quantization import (
    FP8_DTYPES,
    SpyreFP8Linear,
    _checkpoint_files,
    detect_fp8_scheme,
    fp8_expert_weights,
)
from tests.conftest import encode_generation_inputs, resolve_adapter_module_for_test
from tests.model_registry import CAUSAL_LM_MODELS
from tests.spyre.test_e2e_token_compare_spyre import (
    adapter_greedy_steps,
    hf_greedy_steps,
)

pytestmark = pytest.mark.model_harness("causal")

# FP8 checkpoint path -> its unquantized bf16 sibling ("reference").
FP8_REFERENCES: dict[str, str] = {
    str(info["path"]): str(info["reference"])
    for info in CAUSAL_LM_MODELS.values()
    if isinstance(info, dict) and info.get("quant") == "fp8" and "reference" in info
}
FP8_PATHS = list(FP8_REFERENCES)
MODES = ("bf16", "dequantize", "weight_only")

PROMPT = "The capital of France is"
NUM_DECODE = 4
DEVICE_COSINE = 0.99  # Spyre vs CPU, same checkpoint (fp16/bf16 device numerics)
NEAR_TIE = 1.0  # CPU logit gap under which a different greedy token is accepted
FP8_VS_BF16_COSINE = 0.97  # CPU-measured FP8-vs-bf16 cosines are >= 0.98
DEVICE_KL = 0.01  # nats; measured max 9e-4, the same as plain bf16 (8e-4)
FP8_VS_BF16_KL = 0.05  # nats; measured max 7e-3 (CPU-only FP8 vs bf16 alike)
_SAFETENSORS_FP8 = {"e4m3": "F8_E4M3", "e5m2": "F8_E5M2"}


def _reference(model_path: str) -> str:
    reference = FP8_REFERENCES.get(model_path)
    if reference is None:
        pytest.skip(f"{model_path} has no bf16 'reference' in the model registry")
    return reference


def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """KL(P || Q) in nats between the softmax distributions of two logit vectors."""
    n = min(p_logits.shape[0], q_logits.shape[0])
    log_p = torch.log_softmax(p_logits[:n].double(), dim=0)
    log_q = torch.log_softmax(q_logits[:n].double(), dim=0)
    return torch.sum(log_p.exp() * (log_p - log_q)).item()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.shape[0], b.shape[0])
    return torch.nn.functional.cosine_similarity(
        a[:n].float(), b[:n].float(), dim=0
    ).item()


@pytest.mark.parametrize("model_path", FP8_PATHS, ids=FP8_PATHS)
def test_checkpoint_is_fp8(model_path: str) -> None:
    from safetensors import safe_open

    scheme = detect_fp8_scheme(AutoConfig.from_pretrained(model_path))
    assert scheme is not None, f"{model_path}: config declares no FP8 scheme"

    want = _SAFETENSORS_FP8[scheme.fmt]
    names: set[str] = set()
    fp8_weights: list[str] = []
    for f in _checkpoint_files(model_path):
        with safe_open(f, "pt") as st:
            for key in st.keys():
                names.add(key)
                if st.get_slice(key).get_dtype() == want:
                    fp8_weights.append(key)
    assert fp8_weights, f"{model_path}: no {want} tensors in the safetensors files"
    missing = [w for w in fp8_weights if not {f"{w}_scale", f"{w}_scale_inv"} & names]
    assert not missing, f"{model_path}: FP8 weights without a scale: {missing[:5]}"
    print(f"  {model_path}: {len(fp8_weights)} {want} weights, scheme {scheme}")

    ref = _reference(model_path)
    assert (
        detect_fp8_scheme(AutoConfig.from_pretrained(ref)) is None
    ), f"reference {ref} should be unquantized"


def _check_weights_on_card(model: nn.Module, mode: str) -> dict[str, Any]:
    """The card holds what the mode promises; returns counts for the report."""
    fp8 = [m for m in model.modules() if isinstance(m, SpyreFP8Linear)]
    dense = {
        name: m
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and ".layers." in f".{name}"
    }
    if mode != "weight_only":
        assert not fp8, f"{mode}: unexpected SpyreFP8Linear layers"
        bad = {
            n: m.weight.dtype
            for n, m in dense.items()
            if m.weight.dtype != torch.bfloat16
        }
        assert not bad, f"{mode}: decoder linears not bf16: {list(bad.items())[:3]}"
        return {"fp8_layers": 0, "dense_layers": len(dense)}

    assert fp8, "weight_only: no SpyreFP8Linear layers"
    assert not dense, f"weight_only: decoder linears left dense: {list(dense)[:3]}"
    for m in fp8:
        q = m.qweight
        assert q.device.type == "spyre", f"FP8 weight on {q.device}, not spyre"
        assert q.dtype in FP8_DTYPES.values(), f"FP8 weight stored as {q.dtype}"
        assert q.element_size() == 1
        assert m.weight_scale.device.type == "spyre"
    # MoE: fused experts are FP8 pools (gate/up/down) plus fp16 scale pools.
    experts = [m for m in model.modules() if fp8_expert_weights(m) is not None]
    for m in experts:
        for proj in ("gate", "up", "down"):
            q = getattr(m, f"{proj}_proj")
            assert q.device.type == "spyre", f"FP8 expert pool on {q.device}"
            assert q.dtype in FP8_DTYPES.values(), f"expert pool stored as {q.dtype}"
            assert getattr(m, f"{proj}_scale").device.type == "spyre"
    return {
        "fp8_layers": len(fp8),
        "fp8_expert_layers": len(experts),
        "dense_layers": 0,
    }


def _device_drift(
    cpu: list[dict[str, Any]], spyre: list[dict[str, Any]], tokenizer: Any
) -> list[dict[str, Any]]:
    rows = []
    for c, s in zip(cpu, spyre):
        h, a = c["logits"], s["logits"]
        n = min(h.shape[0], a.shape[0])
        gap = (h[c["token"]] - h[s["token"]]).item() if s["token"] < n else float("inf")
        rows.append(
            {
                "step": "prefill" if c["step"] == 0 else f"decode-{c['step']}",
                "cpu": tokenizer.decode([c["token"]]),
                "spyre": tokenizer.decode([s["token"]]),
                "match": c["token"] == s["token"],
                "gap": gap,
                "cosine": _cosine(h, a),
                "kl": _kl(h, a),
                "max_diff": (h[:n] - a[:n]).abs().max().item(),
                "nan": bool(a.isnan().any()),
            }
        )
        if c["token"] != s["token"]:
            break  # inputs differ from here on; later steps are not comparable
    return rows


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model_path", FP8_PATHS, ids=FP8_PATHS)
def test_fp8_drift_spyre(model_path: str, mode: str) -> None:
    reference = _reference(model_path)
    path = reference if mode == "bf16" else model_path
    adapter = resolve_adapter_module_for_test(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    input_ids = encode_generation_inputs(tokenizer, [PROMPT])["input_ids"]

    # CPU references first (the adapter's prepare step patches classes).
    bf16_ref = load_model_common(
        reference, adapter, torch.bfloat16, AutoModelForCausalLM
    )
    bf16_steps = hf_greedy_steps(bf16_ref, input_ids, num_decode=NUM_DECODE)
    del bf16_ref
    if mode == "bf16":
        cpu_steps = bf16_steps
    else:
        cpu_ref = load_model_common(path, adapter, torch.bfloat16, AutoModelForCausalLM)
        cpu_steps = hf_greedy_steps(cpu_ref, input_ids, num_decode=NUM_DECODE)
        del cpu_ref

    model = load_model_common(
        path,
        adapter,
        torch.bfloat16,
        AutoModelForCausalLM,
        fp8_mode="weight_only" if mode == "weight_only" else "dequantize",
    )
    move_model_to_spyre(
        model, adapter, dtype_for_model_path(path, target_device="spyre")
    )
    counts = _check_weights_on_card(model, mode)
    spyre_steps = adapter_greedy_steps(
        adapter._run_forward, model, input_ids, num_decode=NUM_DECODE
    )

    rows = _device_drift(cpu_steps, spyre_steps, tokenizer)
    quant_cos = _cosine(spyre_steps[0]["logits"], bf16_steps[0]["logits"])
    quant_kl = _kl(bf16_steps[0]["logits"], spyre_steps[0]["logits"])
    cpu_quant_kl = _kl(bf16_steps[0]["logits"], cpu_steps[0]["logits"])

    print(f"\n## FP8 drift: {path} [{mode}] {counts}\n")
    print("| Step | CPU | Spyre | Match | CPU gap | Cosine | KL (nats) | Max diff |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['step']} | {r['cpu']!r} | {r['spyre']!r} | "
            f"{'OK' if r['match'] else 'TIE' if r['gap'] < NEAR_TIE else 'FAIL'} | "
            f"{r['gap']:.3f} | {r['cosine']:.5f} | {r['kl']:.2e} | "
            f"{r['max_diff']:.3f} |"
        )
    print(
        f"\nPrefill vs bf16 reference ({reference}, CPU): cosine {quant_cos:.5f}, "
        f"KL {quant_kl:.2e} (CPU-only FP8 vs bf16 KL {cpu_quant_kl:.2e})"
    )
    print(
        "DRIFT_SUMMARY "
        f"{path} {mode} max_device_kl={max(r['kl'] for r in rows):.3e} "
        f"min_device_cos={min(r['cosine'] for r in rows):.5f} "
        f"quant_kl={quant_kl:.3e} cpu_quant_kl={cpu_quant_kl:.3e} quant_cos={quant_cos:.5f}"
    )

    assert not any(r["nan"] for r in rows), "NaN in Spyre logits"
    low = [r for r in rows if r["cosine"] < DEVICE_COSINE]
    assert not low, f"Spyre vs CPU cosine < {DEVICE_COSINE}: {low}"
    high = [r for r in rows if r["kl"] > DEVICE_KL]
    assert not high, f"Spyre vs CPU KL > {DEVICE_KL}: {high}"
    flips = [r for r in rows if not r["match"] and r["gap"] >= NEAR_TIE]
    assert not flips, f"greedy token differs beyond a near-tie: {flips}"
    assert (
        quant_cos >= FP8_VS_BF16_COSINE
    ), f"prefill cosine vs bf16 reference {quant_cos:.5f} < {FP8_VS_BF16_COSINE}"
    assert (
        quant_kl <= FP8_VS_BF16_KL
    ), f"prefill KL vs bf16 reference {quant_kl:.3e} > {FP8_VS_BF16_KL}"
