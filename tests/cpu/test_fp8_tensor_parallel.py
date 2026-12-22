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

"""FP8 weights under tensor parallelism, with simulated ranks (no processes).

Each rank's ``SpyreFP8Linear`` shard must dequantize to exactly the shard of
the dense weight the Spyre TP styles load for that rank (same split as
``Shard.local_shard_size_and_offset``), for tensor / channel / block scales and
uneven splits; the rank outputs must recombine to the full layer; and
``convert_to_spyre_fp8`` must accept a model whose linears HF loaded sharded.

Real multi-process TP loading (``test_tensor_parallel_loading.py``) is not
covered here.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import Shard

FP8_E4M3 = torch.float8_e4m3fn


class _FakeMesh:
    _group = SimpleNamespace(group_name="test_group")

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank

    @staticmethod
    def get_group() -> SimpleNamespace:
        return _FakeMesh._group


def _q():
    import hf_adapters.quantization  # noqa: F401

    return sys.modules["hf_adapters.quantization"]


def _tp():
    import hf_adapters.spyre_tensor_parallel  # noqa: F401

    return sys.modules["hf_adapters.spyre_tensor_parallel"]


def _layer(granularity: str, out_f: int = 384, in_f: int = 320, bias: bool = False):
    torch.manual_seed(0)
    w = torch.randn(out_f, in_f) * 0.05
    block = (128, 128) if granularity == "block" else None
    q, scale = _q().quantize_fp8(w, granularity, block_size=block)
    b = torch.randn(out_f) if bias else None
    return _q().SpyreFP8Linear(
        q, scale, granularity=granularity, block_size=block, bias=b
    )


def _shard(full_size: int, shards: int, rank: int) -> tuple[int, int]:
    size, offset = Shard.local_shard_size_and_offset(full_size, shards, rank)
    return size, offset


GRANULARITIES = ["tensor", "channel", "block"]


@pytest.mark.parametrize("granularity", GRANULARITIES)
@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("style", ["colwise", "rowwise"])
def test_shard_dequantizes_to_dense_shard(granularity, world, style):
    layer = _layer(granularity)
    dense = layer.dequantize(torch.bfloat16)
    dim = 0 if style == "colwise" else 1
    name = _tp().SPYRE_COLWISE if style == "colwise" else _tp().SPYRE_ROWWISE
    for rank in range(world):
        size, offset = _shard(dense.shape[dim], world, rank)
        expected = dense.narrow(dim, offset, size)
        local_shape = tuple(expected.shape)
        shard = _q().shard_fp8_linear_for_tp(
            layer, local_shape, name, _FakeMesh(world, rank)
        )
        assert (shard.out_features, shard.in_features) == local_shape
        assert torch.equal(shard.dequantize(torch.bfloat16), expected), rank
        # Shards are 1 byte per element; scales add < 5 %.
        assert shard.qweight.dtype == torch.uint8


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_grouped_colwise_shard_matches_group_slice(granularity):
    """grouped_colwise_2 on TP=4: ranks {0,1} share KV group 0, {2,3} group 1."""
    layer = _layer(granularity, out_f=256)
    dense = layer.dequantize(torch.bfloat16)
    name = f"{_tp().SPYRE_GROUPED_COLWISE_PREFIX}_2"
    for rank in range(4):
        size, offset = _shard(256, 2, rank // 2)
        expected = dense[offset : offset + size]
        shard = _q().shard_fp8_linear_for_tp(
            layer, tuple(expected.shape), name, _FakeMesh(4, rank)
        )
        assert torch.equal(shard.dequantize(torch.bfloat16), expected)


def test_wrong_local_shape_is_rejected():
    layer = _layer("block")
    with pytest.raises(ValueError, match="is not rank"):
        _q().shard_fp8_linear_for_tp(
            layer, (100, 320), _tp().SPYRE_COLWISE, _FakeMesh(2, 0)
        )
    with pytest.raises(ValueError, match="both dimensions"):
        _q().shard_fp8_linear_for_tp(
            layer, (192, 160), _tp().SPYRE_COLWISE, _FakeMesh(2, 0)
        )


def test_block_scales_refine_when_shard_splits_a_block():
    """384 rows over 3 ranks = 128 each (aligned); over 4 ranks = 96 (split)."""
    layer = _layer("block")
    aligned = _q().shard_fp8_linear_for_tp(
        layer, (128, 320), _tp().SPYRE_COLWISE, _FakeMesh(3, 1)
    )
    assert aligned.block_size == (128, 128)
    split = _q().shard_fp8_linear_for_tp(
        layer, (96, 320), _tp().SPYRE_COLWISE, _FakeMesh(4, 1)
    )
    assert split.block_size[0] < 128
    assert split.weight_scale.numel() * 4 < split.qweight.numel() * 0.05


def _rank_layers(layer, style_name, world, dim):
    layers = []
    full = (layer.out_features, layer.in_features)
    for rank in range(world):
        mesh = _FakeMesh(world, rank)
        size, offset = _shard(full[dim], world, rank)
        local = list(full)
        local[dim] = size
        shard = _q().shard_fp8_linear_for_tp(layer, tuple(local), style_name, mesh)
        if layer.bias is not None:
            bias = layer.bias if dim == 1 else layer.bias[offset : offset + size]
            shard.bias = torch.nn.Parameter(bias.detach().clone(), requires_grad=False)
        _q().install_fp8_tp_forward(shard, full, style_name, mesh)
        layers.append(shard)
    return layers


@pytest.mark.parametrize("granularity", GRANULARITIES)
@pytest.mark.parametrize("bias", [False, True])
def test_colwise_rank_outputs_concatenate_to_full(granularity, bias):
    layer = _layer(granularity, bias=bias)
    x = torch.randn(2, 5, layer.in_features, dtype=torch.bfloat16)
    full = layer(x)
    ranks = _rank_layers(layer, _tp().SPYRE_COLWISE, 3, dim=0)
    outputs = [r(x) for r in ranks]
    assert [r.out_features for r in ranks] == [128, 128, 128]
    torch.testing.assert_close(torch.cat(outputs, dim=-1), full, rtol=0, atol=0)


@pytest.mark.parametrize("granularity", GRANULARITIES)
@pytest.mark.parametrize("bias", [False, True])
def test_rowwise_partials_reduce_to_full_and_add_bias_once(
    monkeypatch, granularity, bias
):
    reduced: list[torch.Tensor] = []

    def fake_all_reduce(value: torch.Tensor, group_name: str) -> torch.Tensor:
        reduced.append(value)  # the local partial, before the bias
        return value

    monkeypatch.setattr(_tp(), "spyre_compiled_all_reduce", fake_all_reduce)
    layer = _layer(granularity, bias=bias)
    x = torch.randn(2, 5, layer.in_features, dtype=torch.float32)
    full = layer(x)
    ranks = _rank_layers(layer, _tp().SPYRE_ROWWISE, 4, dim=1)
    xs = torch.split(x, [r.in_features for r in ranks], dim=-1)
    outputs = [r(xi) for r, xi in zip(ranks, xs)]
    total = sum(reduced)
    if bias:
        total = total + layer.bias
        # Each rank adds the bias exactly once, after the reduction.
        for out, partial in zip(outputs, reduced):
            torch.testing.assert_close(out, partial + layer.bias)
    torch.testing.assert_close(total, full, rtol=1e-5, atol=1e-5)


def test_colwise_gather_output_keeps_global_size():
    layer = _layer("channel")
    name = _tp().SPYRE_COLWISE_GATHER_OUTPUT
    rank0, _ = _rank_layers(layer, name, 2, dim=0)
    assert rank0.out_features == 192
    assert rank0._spyre_global_out_features == 384


def test_rowwise_split_input_slices_full_input(monkeypatch):
    monkeypatch.setattr(_tp(), "spyre_compiled_all_reduce", lambda v, g: v)
    layer = _layer("block")
    x = torch.randn(3, layer.in_features)
    ranks = _rank_layers(layer, _tp().SPYRE_ROWWISE_SPLIT_INPUT, 2, dim=1)
    total = sum(r(x) for r in ranks)  # each rank slices its own input columns
    torch.testing.assert_close(total, layer(x), rtol=1e-5, atol=1e-5)


# --- convert_to_spyre_fp8 on a model whose linears were loaded sharded -------


@pytest.mark.parametrize(
    "layout", ["finegrained-block", "ct-channel-dynamic", "ct-tensor-static"]
)
def test_convert_accepts_tp_sharded_model(tmp_path, monkeypatch, layout):
    """Emulate rank 1 of TP=2: q/k/v/gate/up colwise, o/down rowwise."""
    if layout.startswith("ct-"):
        pytest.importorskip("compressed_tensors")
    from transformers import AutoConfig, AutoModelForCausalLM

    from tests.cpu.test_fp8_quantization import _write_fp8_checkpoint

    _, fp8_dir = _write_fp8_checkpoint(tmp_path, "llama-hd128", layout)
    config = AutoConfig.from_pretrained(fp8_dir)
    kwargs = _q().fp8_load_kwargs(config)
    model = AutoModelForCausalLM.from_pretrained(
        fp8_dir, dtype=torch.bfloat16, **kwargs
    )
    full = {
        n: m.weight.detach().clone()
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
    }
    mesh = _FakeMesh(2, 1)
    styles = {
        "q_proj": _tp().SPYRE_COLWISE,
        "k_proj": _tp().SPYRE_COLWISE,
        "v_proj": _tp().SPYRE_COLWISE,
        "gate_proj": _tp().SPYRE_COLWISE,
        "up_proj": _tp().SPYRE_COLWISE,
        "o_proj": _tp().SPYRE_ROWWISE,
        "down_proj": _tp().SPYRE_ROWWISE,
    }
    for name, module in model.named_modules():
        style = styles.get(name.rsplit(".", 1)[-1])
        if style is None or ".layers." not in name:
            continue
        dim = 0 if style == _tp().SPYRE_COLWISE else 1
        w = module.weight.detach()
        size, offset = _shard(w.shape[dim], 2, 1)
        module.weight = torch.nn.Parameter(
            w.narrow(dim, offset, size).clone(), requires_grad=False
        )
        module._hf_tp_plan = style
        module._hf_device_mesh = mesh

    n = _q().convert_to_spyre_fp8(model, str(fp8_dir), _q().detect_fp8_scheme(config))
    assert n == 7 * model.config.num_hidden_layers
    layer0 = model.model.layers[0]
    q_proj = layer0.self_attn.q_proj
    o_proj = layer0.self_attn.o_proj
    assert isinstance(q_proj, _q().SpyreFP8Linear)
    assert (q_proj.out_features, q_proj.in_features) == (128, 256)
    assert (o_proj.out_features, o_proj.in_features) == (256, 128)
    assert q_proj._hf_tp_plan == _tp().SPYRE_COLWISE
    expected = full["model.layers.0.self_attn.q_proj"][128:]
    assert torch.equal(q_proj.dequantize(torch.bfloat16), expected)


# --- scale tensors fed through the Spyre shard operation (dequantize path) ---


@pytest.mark.parametrize(
    ("shape", "dim", "world", "rank", "expected"),
    [
        # per-tensor scale: replicated
        ((1,), 0, 2, 1, (slice(None),)),
        ((1, 1), 1, 4, 3, (slice(None), slice(None))),
        # per-row scale [out, 1]: rowwise keeps all rows, colwise is a weight-like shard
        ((512, 1), 1, 2, 1, (slice(None), slice(None))),
        # block grid [4, 2] of a 512x256 weight
        ((4, 2), 0, 2, 1, (slice(2, 4), slice(None))),
        ((4, 2), 1, 2, 0, (slice(None), slice(0, 1))),
        ((4, 2), 0, 4, 3, (slice(3, 4), slice(None))),
    ],
)
def test_scale_shard_slices(shape, dim, world, rank, expected):
    got = _tp()._fp8_scale_shard_slices(shape, (512, 256), dim, world, rank, "w")
    assert got == expected


def test_weights_and_weight_pieces_are_not_scales():
    f = _tp()._fp8_scale_shard_slices
    assert f((512, 256), (512, 256), 0, 2, 0, "w") is None  # the weight itself
    assert f((256, 256), (512, 256), 0, 2, 0, "w") is None  # a fused-gate piece
    # per-row scale on a colwise weight: shards like the weight (generic path)
    assert f((512, 1), (512, 256), 0, 2, 1, "w") is None


def test_block_scale_split_by_shard_is_rejected():
    # 384 rows over 4 ranks = 96-row shards: a 128-row scale block is split.
    with pytest.raises(ValueError, match="splits a 128-wide FP8 scale block"):
        _tp()._fp8_scale_shard_slices((3, 2), (384, 256), 0, 4, 1, "w")
