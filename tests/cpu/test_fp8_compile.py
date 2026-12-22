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

"""``SpyreFP8Linear`` inside ``torch.compile`` on CPU (no network).

The adapters run every decoder block through ``torch.compile(dynamic=False)``.
Before touching the chip, check on CPU (Inductor) that the FP8 layer — the
``uint8`` -> FP8 bit view, the float32 dequantize and the block-scale expansion
— traces as one graph and matches eager, alone and inside real adapter blocks.

Whether the Spyre compiler lowers / fuses the same graph is a Phase 2 question.
"""

import sys
import warnings

import pytest
import torch
import torch._dynamo
import torch.nn as nn
from torch._dynamo.utils import counters

from hf_adapters.quantization import SpyreFP8Linear
from tests.conftest import resolve_adapter_module_for_test
from tests.cpu.test_adapter_cpu_accuracy import adapter_greedy_steps
from tests.cpu.test_fp8_quantization import _write_fp8_checkpoint

LAYOUTS = [("tensor", None), ("channel", None), ("block", (128, 128))]
LAYOUT_IDS = ["tensor", "channel", "block128"]


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    counters.clear()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize(("granularity", "block_size"), LAYOUTS, ids=LAYOUT_IDS)
def test_layer_compiles_as_one_graph(granularity, block_size, dtype):
    torch.manual_seed(0)
    layer = SpyreFP8Linear.from_linear(nn.Linear(300, 200), granularity, block_size).to(
        dtype
    )
    x = torch.randn(2, 7, 300, dtype=dtype)

    eager = layer(x)
    compiled = torch.compile(layer, fullgraph=True, dynamic=False)
    out = compiled(x)
    torch.testing.assert_close(out, eager, rtol=0, atol=0)


def _orig(block):
    return getattr(
        block, "_orig_mod", getattr(block, "_torchdynamo_orig_callable", block)
    )


@pytest.mark.parametrize("layout", ["finegrained-block", "ct-channel-dynamic"])
@pytest.mark.parametrize("arch", ["llama-hd64", "qwen3-hd128"])
def test_compiled_blocks_match_dequantized_model(tmp_path, arch, layout):
    """Real adapter blocks, compiled as AutoSpyreModel compiles them.

    Inductor rounds differently from eager for *any* bf16 block (fused
    reductions), so the reference for the FP8 model is the same checkpoint
    loaded with ``fp8_mode="dequantize"`` and compiled the same way: the two
    must agree bit for bit, with no graph breaks.
    """
    if layout.startswith("ct-"):
        pytest.importorskip("compressed_tensors")
    import hf_adapters.quantization  # noqa: F401

    auto_spyre_model = sys.modules["hf_adapters.auto_spyre_model"]
    fp8_cls = sys.modules["hf_adapters.quantization"].SpyreFP8Linear
    _, fp8_dir = _write_fp8_checkpoint(tmp_path, arch, layout)
    adapter_mod = resolve_adapter_module_for_test(str(fp8_dir))
    input_ids = torch.tensor([[1, 17, 42, 99, 7, 256, 3, 64]])

    results = {}
    for mode in ("dequantize", "weight_only"):
        torch._dynamo.reset()
        counters.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = auto_spyre_model.AutoSpyreModelForCausalLM.from_pretrained(
                str(fp8_dir), fp8_mode=mode
            )
        assert all(_orig(b) is not b for b in model._spyre_compiled_blocks)
        n_fp8 = sum(isinstance(m, fp8_cls) for m in model.modules())
        compiled = adapter_greedy_steps(adapter_mod._run_forward, model, input_ids)
        assert counters["graph_break"] == {}, dict(counters["graph_break"])
        model._spyre_compiled_blocks = [_orig(b) for b in model._spyre_compiled_blocks]
        eager = adapter_greedy_steps(adapter_mod._run_forward, model, input_ids)
        results[mode] = (n_fp8, compiled, eager)

    assert results["dequantize"][0] == 0
    assert results["weight_only"][0] == 14  # 7 projections x 2 layers
    for f, d in zip(results["weight_only"][1], results["dequantize"][1]):
        assert torch.equal(f["logits"], d["logits"]), f"step {d['step']}"
    for c, e in zip(results["weight_only"][1], results["weight_only"][2]):
        cos = torch.nn.functional.cosine_similarity(c["logits"], e["logits"], dim=0)
        assert cos >= 0.999, f"step {e['step']}: compiled vs eager cosine {cos:.6f}"
