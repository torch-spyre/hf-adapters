"""Model weights in generated op test cases name their Spyre upload layout.

``model.to("spyre")`` (torch-spyre's ``patch_module_to_for_spyre``) uploads a
2D ``nn.Linear`` weight with ``_dma_to_spyre_dim_order_swapped`` and a 2D
``nn.Embedding`` table whose hidden dim tiles into sticks with
``_dma_to_spyre_indirect_access``. ``TorchOpCollector(model=...)`` records that
choice on the tensor entry of each op input that is such a weight:

    device_options: dim_order_swapped | indirect_access

and emits no ``device_options`` for any other tensor. ``spyre_dma_layout`` makes the
decision without importing torch_spyre, from the module that holds the weight,
not from the op that reads it.

The model runs on the ``meta`` device in float16, the only setting in which the
collector emits test cases without real hardware, so this runs on CPU:

    pytest --noconftest tests/test_torchop_yaml_device_options.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

_UTILS = Path(__file__).resolve().parents[1] / "utils" / "model_ops" / "utils"

_F16 = torch.float16
_DEV = "meta"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, _UTILS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def layout():
    return _load("_spyre_dma_layout_test", "spyre_dma_layout.py")


@pytest.fixture(scope="module")
def module():
    return _load("_torchop_yaml_device_options", "torchop_yaml.py")


# ---- spyre_dma_layout: the decision -----------------------------------------


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("inv_freq", torch.ones(d // 2))


class _TinyLM(nn.Module):
    """Embedding -> one block -> LM head, optionally tied to the embedding."""

    def __init__(self, vocab=50, d=128, tie=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.block = _Block(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.embed.weight

    def forward(self, ids):
        h = self.embed(ids)
        h = self.block.norm(self.block.q(h))
        return self.lm_head(h)


def _meta_tiny_lm(tie=True, **kwargs):
    # .to() re-creates parameters, which unties them, so tie after moving.
    model = _TinyLM(tie=False, **kwargs).to(dtype=_F16, device=_DEV)
    if tie:
        model.lm_head.weight = model.embed.weight
    return model


def test_linear_weight_is_dim_order_swapped(layout):
    model = _meta_tiny_lm()
    kind = layout.spyre_dma_kind(model, model.block.q.weight)
    assert kind is layout.SpyreDmaKind.DIM_ORDER_SWAPPED


def test_embedding_weight_is_indirect_access(layout):
    model = _meta_tiny_lm()
    kind = layout.spyre_dma_kind(model, model.embed.weight)
    assert kind is layout.SpyreDmaKind.INDIRECT_ACCESS


def test_tied_lm_head_takes_the_embedding_layout(layout):
    """The embedding is walked first, so the head it is tied to is a gather
    table on device even though F.linear reads it."""
    model = _meta_tiny_lm(tie=True)
    assert layout.spyre_dma_kind(model, "lm_head.weight") is (
        layout.SpyreDmaKind.INDIRECT_ACCESS
    )


def test_untied_lm_head_is_dim_order_swapped(layout):
    model = _meta_tiny_lm(tie=False)
    assert layout.spyre_dma_kind(model, model.lm_head.weight) is (
        layout.SpyreDmaKind.DIM_ORDER_SWAPPED
    )


@pytest.mark.parametrize(
    "tensor_of",
    [
        pytest.param(lambda m: m.block.q.bias, id="linear-bias"),
        pytest.param(lambda m: m.block.norm.weight, id="layernorm-weight"),
        pytest.param(lambda m: m.block.inv_freq, id="buffer"),
        pytest.param(lambda m: torch.ones(3), id="activation"),
    ],
)
def test_other_tensors_are_other(layout, tensor_of):
    model = _meta_tiny_lm()
    kind = layout.spyre_dma_kind(model, tensor_of(model))
    assert kind is layout.SpyreDmaKind.OTHER


@pytest.mark.parametrize(
    "hidden, dtype, expected",
    [
        pytest.param(128, None, "INDIRECT_ACCESS", id="fp16-128-tiles"),
        pytest.param(100, None, "OTHER", id="fp16-100-does-not-tile"),
        pytest.param(96, None, "OTHER", id="fp16-96-does-not-tile"),
        # fp32 sticks hold 32 elements, so .to("spyre", torch.float32) tiles 96.
        pytest.param(96, torch.float32, "INDIRECT_ACCESS", id="to-fp32-96-tiles"),
    ],
)
def test_embedding_needs_hidden_dim_to_tile_into_sticks(
    layout, hidden, dtype, expected
):
    model = nn.Embedding(10, hidden).to(dtype=_F16, device=_DEV)
    kind = layout.spyre_dma_kind(model, model.weight, dtype=dtype)
    assert kind is layout.SpyreDmaKind[expected]


def test_module_overriding_apply_keeps_default_layout(layout):
    """torch-spyre moves such a subtree with module._apply and the default
    layout, so its Linear weight is not dim_order_swapped."""

    class OwnApply(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def _apply(self, fn, recurse=True):
            return super()._apply(fn, recurse)

    model = nn.Sequential(OwnApply(), nn.Linear(8, 8))
    assert layout.spyre_dma_kind(model, model[0].lin.weight) is (
        layout.SpyreDmaKind.OTHER
    )
    assert layout.spyre_dma_kind(model, model[1].weight) is (
        layout.SpyreDmaKind.DIM_ORDER_SWAPPED
    )


def test_unknown_path_raises(layout):
    with pytest.raises(KeyError):
        layout.spyre_dma_kind(_meta_tiny_lm(), "no.such.weight")


def test_layout_module_does_not_import_torch_spyre():
    source = (_UTILS / "spyre_dma_layout.py").read_text()
    assert "import torch_spyre" not in source
    assert "from torch_spyre" not in source


# ---- TorchOpCollector: the YAML sub-entry -----------------------------------


def _collect(collector_cls, fn, *inputs, model=None, dtype=None):
    collector_cls.test_cases_yaml = []
    collector_cls.test_cases_norm_yaml = []
    collector_cls.op_param_map = {}
    collector_cls.test_case_count = {}
    collector_cls.test_gen_ops_set = set()
    torch._dynamo.reset()
    with collector_cls(model=model, dtype=dtype):
        torch.compile(fn, backend="inductor")(*inputs)
    return list(collector_cls.test_cases_yaml)


def _cases(cases, op_name):
    found = [tc for tc in cases if tc["name"] == op_name]
    assert found, f"no test case emitted for {op_name}"
    return found


def _arg_tensor(case, i):
    return case["sample_inputs_func"]["args"][i]["tensor"]


def _ids():
    return torch.zeros(1, 4, dtype=torch.int64, device=_DEV)


def test_weights_get_device_options_sub_entry(module):
    model = _meta_tiny_lm(tie=True)
    cases = _collect(module.TorchOpCollector, model, _ids(), model=model)

    (embedding,) = _cases(cases, "torch.nn.functional.embedding")
    assert _arg_tensor(embedding, 0).get("device_options") is None  # token ids
    assert _arg_tensor(embedding, 1)["device_options"] == "indirect_access"

    linears = _cases(cases, "torch.nn.functional.linear")
    by_kind = {_arg_tensor(tc, 1)["device_options"]: tc for tc in linears}
    # block.q reads a Linear weight; the tied lm_head reads the embedding table.
    assert set(by_kind) == {"dim_order_swapped", "indirect_access"}
    q = by_kind["dim_order_swapped"]
    assert _arg_tensor(q, 0).get("device_options") is None  # activation
    assert _arg_tensor(q, 2).get("device_options") is None  # bias


def test_layer_norm_weight_gets_no_sub_entry(module):
    model = _meta_tiny_lm()
    cases = _collect(module.TorchOpCollector, model, _ids(), model=model)
    (norm,) = _cases(cases, "torch.nn.functional.layer_norm")
    for inp in norm["sample_inputs_func"]["args"]:
        if "tensor" in inp:
            assert "device_options" not in inp["tensor"]


def test_same_shape_in_another_layout_is_a_separate_case(module):
    """Two F.linear calls with identical shapes, one reading a Linear weight
    and one a tied embedding table, must not be deduplicated into one case."""

    class TwoHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 128)
            self.proj = nn.Linear(128, 64, bias=False)
            self.head = nn.Linear(128, 64, bias=False)

        def forward(self, x):
            return self.proj(x) + self.head(x)

    model = TwoHeads().to(dtype=_F16, device=_DEV)
    model.head.weight = model.embed.weight
    x = torch.zeros(1, 4, 128, dtype=_F16, device=_DEV)
    cases = _collect(module.TorchOpCollector, model, x, model=model)
    kinds = sorted(
        _arg_tensor(tc, 1)["device_options"]
        for tc in _cases(cases, "torch.nn.functional.linear")
    )
    assert kinds == ["dim_order_swapped", "indirect_access"]


def test_weight_passed_as_kwarg_gets_sub_entry(module):
    class KwLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(128, 64)

        def forward(self, x):
            return F.linear(x, weight=self.lin.weight, bias=self.lin.bias)

    model = KwLinear().to(dtype=_F16, device=_DEV)
    x = torch.zeros(1, 4, 128, dtype=_F16, device=_DEV)
    cases = _collect(module.TorchOpCollector, model, x, model=model)
    (linear,) = _cases(cases, "torch.nn.functional.linear")
    kwargs = linear["sample_inputs_func"]["kwargs"]
    assert kwargs["weight"]["tensor"]["device_options"] == "dim_order_swapped"
    assert "device_options" not in kwargs["bias"]["tensor"]


def test_dtype_argument_reaches_the_decision(module):
    """An fp16 table with hidden 96 does not tile 64-element sticks, but
    .to("spyre", torch.float32) gives it 32-element sticks."""
    model = nn.Embedding(10, 96).to(dtype=_F16, device=_DEV)
    weight_of = lambda cases: _arg_tensor(  # noqa: E731
        _cases(cases, "torch.nn.functional.embedding")[0], 1
    )
    as_fp16 = _collect(module.TorchOpCollector, model, _ids(), model=model)
    assert "device_options" not in weight_of(as_fp16)
    as_fp32 = _collect(
        module.TorchOpCollector, model, _ids(), model=model, dtype=torch.float32
    )
    assert weight_of(as_fp32)["device_options"] == "indirect_access"


def _tensor_entries(obj):
    if isinstance(obj, dict):
        if "tensor" in obj and isinstance(obj["tensor"], dict):
            yield obj["tensor"]
        for value in obj.values():
            yield from _tensor_entries(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _tensor_entries(value)


def test_without_model_no_sub_entry_is_emitted(module):
    model = _meta_tiny_lm()
    cases = _collect(module.TorchOpCollector, model, _ids())
    tensors = list(_tensor_entries(cases))
    assert tensors
    assert not any("device_options" in t for t in tensors)


def test_compiled_model_wrapper_is_accepted(module):
    """Scripts that do ``model = torch.compile(model)`` pass the
    OptimizedModule wrapper; its _orig_mod holds the weights."""
    model = _meta_tiny_lm(tie=True)
    compiled = torch.compile(model, backend="inductor")
    collector_cls = module.TorchOpCollector
    collector_cls.test_cases_yaml = []
    collector_cls.test_cases_norm_yaml = []
    collector_cls.op_param_map = {}
    collector_cls.test_case_count = {}
    collector_cls.test_gen_ops_set = set()
    torch._dynamo.reset()
    with collector_cls(model=compiled):
        compiled(_ids())
    cases = list(collector_cls.test_cases_yaml)
    (embedding,) = _cases(cases, "torch.nn.functional.embedding")
    assert _arg_tensor(embedding, 1)["device_options"] == "indirect_access"
    kinds = {
        _arg_tensor(tc, 1)["device_options"]
        for tc in _cases(cases, "torch.nn.functional.linear")
    }
    assert kinds == {"dim_order_swapped", "indirect_access"}
