"""Index tensors in generated op test cases must hold valid, distinct indices.

``TorchOpCollector`` records each op's tensor inputs as YAML ``init`` specs. An
index tensor that writes into another tensor (``index_copy``, ``scatter``,
``index_put``, ``setitem``, ``put_``) must not repeat an index: with duplicates
the op picks one of several writes to the same slot, so the result is
nondeterministic and cannot be compared against a reference. Such tensors are
emitted as

    init: randperm
    init_args: {high: <size of the indirectly accessed dim>, numel: <index numel>}

and the YAML reader draws ``randperm(high)`` and slices/reshapes it to the
index tensor's shape. A ``scatter`` index has the input's rank and needs distinct
values only within each slice along ``dim``, so its ``init_args`` also carry
``dim``; the reader then draws an independent ``randperm(high)`` per slice and
keeps the first ``shape[dim]`` values.

The ops are traced on the ``meta`` device in float16, the only setting in which
the collector emits test cases without real hardware, so this runs on CPU:

    pytest --noconftest tests/test_torchop_yaml_index_init.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_TORCHOP_YAML = (
    Path(__file__).resolve().parents[1]
    / "utils"
    / "model_ops"
    / "utils"
    / "torchop_yaml.py"
)

_DEV = "meta"
_F16 = torch.float16
_I64 = torch.int64


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("_torchop_yaml_index", _TORCHOP_YAML)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f16(*shape):
    return torch.zeros(*shape, dtype=_F16, device=_DEV)


def _idx(*shape):
    return torch.zeros(*shape, dtype=_I64, device=_DEV)


def _collect(collector, fn, *inputs):
    """Compile ``fn`` under the collector and return the emitted test cases."""
    collector.test_cases_yaml = []
    collector.test_cases_norm_yaml = []
    collector.op_param_map = {}
    collector.test_case_count = {}
    collector.test_gen_ops_set = set()
    torch._dynamo.reset()
    with collector():
        torch.compile(fn, backend="inductor")(*inputs)
    return list(collector.test_cases_yaml)


def _index_spec(cases, op_name, where):
    """Return the YAML tensor spec of the index tensor of ``op_name``.

    ``where`` is ``("arg", i)`` for a positional tensor, ``("arg_list", i, k)``
    for element ``k`` of a positional tensor list, or ``("kwarg", name)``.
    """
    matches = [tc for tc in cases if tc["name"] == op_name]
    assert matches, f"no test case emitted for {op_name}"
    inputs = matches[0]["sample_inputs_func"]
    if where[0] == "arg":
        return inputs["args"][where[1]]["tensor"]
    if where[0] == "arg_list":
        return inputs["args"][where[1]]["tensor_list"][where[2]]
    return inputs["kwargs"][where[1]]["tensor"]


def _setitem(x, idx, src):
    y = x.clone()
    y[idx] = src
    return y


# (op_name, fn, inputs, where, expected high, expected numel)
# The indexed tensor is always 8 x 16, so ``high`` is 8 for dim 0 and 16 for dim 1.
_CASES = [
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, 0, i, s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 2),
        8,
        4,
        id="index_copy-dim0",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, 1, i, s),
        (_f16(8, 16), _idx(4), _f16(8, 4)),
        ("arg", 2),
        16,
        4,
        id="index_copy-dim1",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, -1, i, s),
        (_f16(8, 16), _idx(4), _f16(8, 4)),
        ("arg", 2),
        16,
        4,
        id="index_copy-negative-dim",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, 0, i, s),
        (_f16(8, 16), _idx(8), _f16(8, 16)),
        ("arg", 2),
        8,
        8,
        id="index_copy-numel-equals-high",
    ),
    pytest.param(
        "torch.index_copy_",
        lambda x, i, s: x.clone().index_copy_(0, i, s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 2),
        8,
        4,
        id="index_copy_-method",
    ),
    pytest.param(
        "torch.setitem",
        _setitem,
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 1),
        8,
        4,
        id="setitem-tensor-index",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, dim=0, index=i, source=s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("kwarg", "index"),
        8,
        4,
        id="index_copy-kwargs",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: torch.index_copy(x, 1, index=i, source=s),
        (_f16(8, 16), _idx(4), _f16(8, 4)),
        ("kwarg", "index"),
        16,
        4,
        id="index_copy-positional-dim-kwarg-index",
    ),
    pytest.param(
        "torch.index_copy",
        lambda x, i, s: x.index_copy(dim=0, index=i, source=s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("kwarg", "index"),
        8,
        4,
        id="index_copy-method-kwargs",
    ),
    pytest.param(
        "torch.index_copy_",
        lambda x, i, s: x.clone().index_copy_(dim=0, index=i, source=s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("kwarg", "index"),
        8,
        4,
        id="index_copy_-method-kwargs",
    ),
    pytest.param(
        "torch.put_",
        lambda x, i, s: x.clone().put_(index=i, source=s),
        (_f16(8, 16), _idx(4), _f16(4)),
        ("kwarg", "index"),
        128,
        4,
        id="put_-kwargs",
    ),
    pytest.param(
        "torch.index_put",
        lambda x, i, s: torch.index_put(x, (i,), s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 1),
        8,
        4,
        id="index_put-single-index",
    ),
    pytest.param(
        "torch.index_put",
        lambda x, i, j, s: torch.index_put(x, (i, j), s),
        (_f16(8, 16), _idx(4), _idx(4), _f16(4)),
        ("arg_list", 1, 1),
        16,
        4,
        id="index_put-two-indices-second-dim",
    ),
    pytest.param(
        "torch.index_put",
        lambda x, i, j, s: torch.index_put(x, (i, j), s),
        (_f16(8, 16), _idx(4), _idx(4), _f16(4)),
        ("arg_list", 1, 0),
        8,
        4,
        id="index_put-two-indices-first-dim",
    ),
    pytest.param(
        "torch.index_put",
        lambda x, i, s: torch.index_put(x, (i,), s, accumulate=False),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 1),
        8,
        4,
        id="index_put-accumulate-false",
    ),
    pytest.param(
        "torch.index_put_",
        lambda x, i, s: x.clone().index_put_((i,), s),
        (_f16(8, 16), _idx(4), _f16(4, 16)),
        ("arg", 1),
        8,
        4,
        id="index_put_-method",
    ),
    pytest.param(
        "torch.put_",
        lambda x, i, s: x.clone().put_(i, s),
        (_f16(8, 16), _idx(4), _f16(4)),
        ("arg", 1),
        128,
        4,
        id="put_-flat-index",
    ),
    pytest.param(
        "torch.put",
        lambda x, i, s: torch.put(x, i, s),
        (_f16(8, 16), _idx(4), _f16(4)),
        ("arg", 1),
        128,
        4,
        id="put-flat-index",
    ),
]


@pytest.mark.parametrize("op_name, fn, inputs, where, high, numel", _CASES)
def test_writing_index_uses_randperm(module, op_name, fn, inputs, where, high, numel):
    cases = _collect(module.TorchOpCollector, fn, *inputs)
    spec = _index_spec(cases, op_name, where)
    assert spec["init"] == "randperm"
    assert spec["init_args"] == {"high": high, "numel": numel}


# (op_name, fn, inputs, where, expected high, expected numel, expected dim)
# The scattered-into tensor is 8 x 16; ``dim`` is normalized to be non-negative.
_SCATTER_CASES = [
    pytest.param(
        "torch.scatter",
        lambda x, i, s: torch.scatter(x, 0, i, s),
        (_f16(8, 16), _idx(4, 16), _f16(4, 16)),
        ("arg", 2),
        8,
        64,
        0,
        id="scatter-src",
    ),
    pytest.param(
        "torch.scatter",
        lambda x, i: torch.scatter(x, 0, i, 1.0),
        (_f16(8, 16), _idx(4, 16)),
        ("arg", 2),
        8,
        64,
        0,
        id="scatter-value",
    ),
    pytest.param(
        "torch.scatter",
        lambda x, i, s: torch.scatter(x, 1, i, s),
        (_f16(8, 16), _idx(8, 4), _f16(8, 4)),
        ("arg", 2),
        16,
        32,
        1,
        id="scatter-dim1",
    ),
    pytest.param(
        "torch.scatter",
        lambda x, i, s: torch.scatter(x, -1, i, s),
        (_f16(8, 16), _idx(8, 4), _f16(8, 4)),
        ("arg", 2),
        16,
        32,
        1,
        id="scatter-negative-dim",
    ),
    pytest.param(
        "torch.scatter",
        lambda x, i, s: torch.scatter(x, 0, i, s),
        (_f16(8, 16), _idx(8, 16), _f16(8, 16)),
        ("arg", 2),
        8,
        128,
        0,
        id="scatter-slice-equals-high",
    ),
    pytest.param(
        "torch.scatter",
        lambda x, i, s: torch.scatter(x, 0, index=i, src=s),
        (_f16(8, 16), _idx(4, 16), _f16(4, 16)),
        ("kwarg", "index"),
        8,
        64,
        0,
        id="scatter-kwargs",
    ),
    pytest.param(
        "torch.scatter_",
        lambda x, i, s: x.clone().scatter_(0, i, s),
        (_f16(8, 16), _idx(4, 16), _f16(4, 16)),
        ("arg", 2),
        8,
        64,
        0,
        id="scatter_-method",
    ),
]


@pytest.mark.parametrize("op_name, fn, inputs, where, high, numel, dim", _SCATTER_CASES)
def test_scatter_index_uses_randperm_per_slice(
    module, op_name, fn, inputs, where, high, numel, dim
):
    cases = _collect(module.TorchOpCollector, fn, *inputs)
    spec = _index_spec(cases, op_name, where)
    assert spec["init"] == "randperm"
    assert spec["init_args"] == {"high": high, "numel": numel, "dim": dim}


def test_scatter_slice_longer_than_high_falls_back_to_randint(module):
    """10 rows cannot be distinct values in [0, 8)."""
    cases = _collect(
        module.TorchOpCollector,
        lambda x, i, s: torch.scatter(x, 0, i, s),
        _f16(8, 16),
        _idx(10, 16),
        _f16(10, 16),
    )
    spec = _index_spec(cases, "torch.scatter", ("arg", 2))
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": 8}


@pytest.mark.parametrize(
    "op_name, fn",
    [
        pytest.param(
            "torch.scatter_add",
            lambda x, i, s: torch.scatter_add(x, 0, i, s),
            id="scatter_add",
        ),
        pytest.param(
            "torch.scatter_reduce",
            lambda x, i, s: torch.scatter_reduce(x, 0, i, s, "sum"),
            id="scatter_reduce",
        ),
    ],
)
@pytest.mark.parametrize(
    "index_shape, src_shape",
    [
        pytest.param((4, 16), (4, 16), id="numel-above-high"),
        # 4 elements fit in [0, 8), yet the index must still allow duplicates.
        pytest.param((4, 1), (4, 1), id="numel-within-high"),
    ],
)
def test_accumulating_scatter_keeps_duplicate_indices(
    module, op_name, fn, index_shape, src_shape
):
    """Duplicates are well defined for accumulating scatters, so their index
    stays ``randint`` (bounded by the scattered dim) to exercise accumulation."""
    cases = _collect(
        module.TorchOpCollector, fn, _f16(8, 16), _idx(*index_shape), _f16(*src_shape)
    )
    spec = _index_spec(cases, op_name, ("arg", 2))
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": 8}


def test_accumulating_scatter_kwarg_index_keeps_randint(module):
    cases = _collect(
        module.TorchOpCollector,
        lambda x, i, s: torch.scatter_add(x, 0, index=i, src=s),
        _f16(8, 16),
        _idx(4, 1),
        _f16(4, 1),
    )
    spec = _index_spec(cases, "torch.scatter_add", ("kwarg", "index"))
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": 8}


def test_per_slice_randperm_expression_is_runnable(module):
    """The script form must give distinct values within each slice along dim."""
    node = torch.fx.Graph().placeholder("x")
    expr = module.sanitize_arg(node, [4, 16], _I64, 8, device="'cpu'", randperm_dim=0)
    value = eval(expr, {"torch": torch})  # noqa: S307 - expression built above
    assert value.shape == (4, 16)
    assert value.dtype == _I64
    assert int(value.min()) >= 0 and int(value.max()) < 8
    for col in range(16):
        assert value[:, col].unique().numel() == 4


def test_index_with_more_elements_than_high_falls_back_to_randint(module):
    """A permutation of ``high`` values cannot fill more than ``high`` slots."""
    cases = _collect(
        module.TorchOpCollector,
        lambda x, i, s: torch.index_copy(x, 0, i, s),
        _f16(8, 16),
        _idx(12),
        _f16(12, 16),
    )
    spec = _index_spec(cases, "torch.index_copy", ("arg", 2))
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": 8}


def test_non_index_integer_tensor_keeps_default_randint(module):
    """Integer tensors without index semantics keep ``randint(1000)``."""
    spec = module.build_tensor_details([2, 3], [3, 1], 0, _I64, _DEV)
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": module.DEFAULT_RANDINT_LIMIT}


def test_randperm_expression_in_sanitized_arg_is_runnable(module):
    """The script form of a randperm input must evaluate to distinct indices."""
    node = torch.fx.Graph().placeholder("x")
    expr = module.sanitize_arg(node, [2, 3], _I64, 16, device="'cpu'")
    assert expr.startswith("torch.randperm(16,")
    value = eval(expr, {"torch": torch})  # noqa: S307 - expression built above
    assert value.shape == (2, 3)
    assert value.unique().numel() == 6
    assert int(value.min()) >= 0 and int(value.max()) < 16


def test_histc_bounds_input_by_max(module):
    """The input covers [min, max] inclusive; randint's high is exclusive."""
    limit = module.TorchOpCollector._compute_randintlimit(
        "torch.histc", 0, _I64, [], [], {"bins": 8, "min": 0, "max": 7}
    )
    assert limit == 8
    spec = module.build_tensor_details(
        [4], [1], 0, _I64, _DEV, limit, allow_randperm=False
    )
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": 8}


def test_histc_requires_min_zero(module):
    with pytest.raises(AssertionError, match="min=0"):
        module.TorchOpCollector._compute_randintlimit(
            "torch.histc", 0, _I64, [], [], {"bins": 8, "min": 1, "max": 7}
        )


def test_tensor_placeholder_is_not_symbolic(module):
    """A tensor graph input inside a tuple argument must not skip the op.

    ``is_symbolic_list`` flags placeholders because dynamo passes SymInts as
    graph inputs; a placeholder holding a tensor (``index_put``'s indices when
    they are graph inputs) carries no free symbol.
    """
    graph = torch.fx.Graph()
    tensor_input = graph.placeholder("idx")
    tensor_input.meta["example_value"] = _idx(4)
    symbol_input = graph.placeholder("s0")
    symbol_input.meta["example_value"] = 4

    collector = module.TorchOpCollector
    assert not collector.is_symbolic_list(tensor_input)
    assert collector.is_symbolic_list(symbol_input)


# Read-only index ops: the index must stay within the indexed dim, or the op
# raises on the reference run. Duplicates are harmless here, so an index with
# more elements than ``high`` simply falls back to ``randint``.
# (op_name, fn, inputs, where, expected init, expected init_args)
_READ_INDEX_CASES = [
    pytest.param(
        "torch.nn.functional.embedding",
        lambda i, w: torch.nn.functional.embedding(i, w),
        (_idx(4), _f16(8, 16)),
        ("arg", 0),
        "randperm",
        {"high": 8, "numel": 4},
        id="embedding-rows",
    ),
    pytest.param(
        "torch.nn.functional.embedding",
        # token_type_embeddings: a 2-row table read by a whole sequence.
        lambda i, w: torch.nn.functional.embedding(i, w),
        (_idx(1, 13), _f16(2, 16)),
        ("arg", 0),
        "randint",
        {"high": 2},
        id="embedding-more-ids-than-rows",
    ),
    pytest.param(
        "torch.nn.functional.embedding",
        lambda i, w: torch.nn.functional.embedding(i, w, padding_idx=1),
        (_idx(2, 3), _f16(8, 16)),
        ("arg", 0),
        "randperm",
        {"high": 8, "numel": 6},
        id="embedding-padding-idx",
    ),
    pytest.param(
        "torch.gather",
        lambda x, i: torch.gather(x, 1, i),
        (_f16(8, 16), _idx(2, 4)),
        ("arg", 2),
        "randperm",
        {"high": 16, "numel": 8},
        id="gather-dim1",
    ),
    pytest.param(
        "torch.gather",
        lambda x, i: torch.gather(x, 0, i),
        (_f16(8, 16), _idx(4, 16)),
        ("arg", 2),
        "randint",
        {"high": 8},
        id="gather-dim0-more-ids-than-rows",
    ),
    pytest.param(
        "torch.gather",
        # As XLM-RoBERTa calls it: dim and index passed by keyword.
        lambda x, i: torch.gather(x, dim=1, index=i),
        (_f16(1, 514), _idx(1, 512)),
        ("kwarg", "index"),
        "randperm",
        {"high": 514, "numel": 512},
        id="gather-kwargs",
    ),
    pytest.param(
        "torch.getitem",
        # padding_mask[batch_idx, kv_idx] in transformers' masking_utils.
        lambda x, b, k: x[b, k],
        (_f16(1, 512), _idx(1, 1, 1, 1), _idx(1, 1, 1, 512)),
        ("arg_list", 1, 0),
        "randperm",
        {"high": 1, "numel": 1},
        id="getitem-tuple-first-dim",
    ),
    pytest.param(
        "torch.getitem",
        lambda x, b, k: x[b, k],
        (_f16(1, 512), _idx(1, 1, 1, 1), _idx(1, 1, 1, 512)),
        ("arg_list", 1, 1),
        "randperm",
        {"high": 512, "numel": 512},
        id="getitem-tuple-second-dim",
    ),
    pytest.param(
        "torch.getitem",
        lambda x, i, j: x[i, j],
        (_f16(8, 16), _idx(20), _idx(20)),
        ("arg_list", 1, 1),
        "randint",
        {"high": 16},
        id="getitem-tuple-more-ids-than-dim",
    ),
    pytest.param(
        "torch.getitem",
        lambda x, j: x[:, j],
        (_f16(8, 16), _idx(4)),
        ("arg", 1),
        "randperm",
        {"high": 16, "numel": 4},
        id="getitem-after-slice",
    ),
    pytest.param(
        "torch.getitem",
        lambda x, j: x[1, j],
        (_f16(4, 8, 16), _idx(4)),
        ("arg", 1),
        "randperm",
        {"high": 8, "numel": 4},
        id="getitem-after-int",
    ),
    pytest.param(
        "torch.getitem",
        lambda x, j: x[None, j],
        (_f16(8, 16), _idx(4)),
        ("arg", 1),
        "randperm",
        {"high": 8, "numel": 4},
        id="getitem-after-newaxis",
    ),
    pytest.param(
        "torch.getitem",
        # The dim after an Ellipsis depends on the elements to its right.
        lambda x, j: x[..., j],
        (_f16(8, 16), _idx(4)),
        ("arg", 1),
        "randint",
        {"high": 1000},
        id="getitem-after-ellipsis-unbounded",
    ),
]


@pytest.mark.parametrize(
    "op_name, fn, inputs, where, init, init_args", _READ_INDEX_CASES
)
def test_read_index_is_bounded_by_indexed_dim(
    module, op_name, fn, inputs, where, init, init_args
):
    cases = _collect(module.TorchOpCollector, fn, *inputs)
    spec = _index_spec(cases, op_name, where)
    assert spec["init"] == init
    assert spec["init_args"] == init_args


def test_embedding_table_is_not_bounded(module):
    """Only the index is bounded; the float table keeps ``rand``."""
    cases = _collect(
        module.TorchOpCollector,
        lambda i, w: torch.nn.functional.embedding(i, w),
        _idx(4),
        _f16(8, 16),
    )
    spec = _index_spec(cases, "torch.nn.functional.embedding", ("arg", 1))
    assert spec["init"] == "rand"


def test_gather_input_keeps_default_randint(module):
    """gather's integer *input* holds values, not indices, so it stays unbounded."""
    cases = _collect(
        module.TorchOpCollector,
        lambda x, i: torch.gather(x, dim=1, index=i),
        _idx(1, 514),
        _idx(1, 512),
    )
    spec = _index_spec(cases, "torch.gather", ("arg", 0))
    assert spec["init"] == "randint"
    assert spec["init_args"] == {"high": module.DEFAULT_RANDINT_LIMIT}


@pytest.mark.parametrize(
    "item, shape, dtype, expected",
    [
        pytest.param(0, None, None, 3, id="int"),
        pytest.param(slice(None), None, None, 3, id="slice"),
        pytest.param("tensor", [4], _I64, 3, id="int-tensor"),
        pytest.param("tensor", [4, 8], torch.bool, 4, id="bool-mask-consumes-its-ndim"),
        pytest.param(None, None, None, 2, id="newaxis-consumes-none"),
        pytest.param(Ellipsis, None, None, None, id="ellipsis-is-unknown"),
    ],
)
def test_next_indexed_dim(module, item, shape, dtype, expected):
    assert module.TorchOpCollector._next_indexed_dim(2, item, shape, dtype) == expected


def test_next_indexed_dim_stays_unknown(module):
    assert module.TorchOpCollector._next_indexed_dim(None, 0) is None


@pytest.mark.parametrize(
    "dim, expected",
    [
        pytest.param(0, 8, id="dim0"),
        pytest.param(1, 16, id="dim1"),
        pytest.param(2, None, id="past-last-dim"),
    ],
)
def test_subscript_tuple_bound_by_addressed_dim(module, dim, expected):
    limit = module.TorchOpCollector._compute_randintlimit(
        "torch.getitem", 1, _I64, [8, 16], [], tuple_index=dim
    )
    assert limit == (module.DEFAULT_RANDINT_LIMIT if expected is None else expected)
