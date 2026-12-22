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
Shared utilities for HuggingFace Transformers adapters on Spyre.

Provides RoPE precomputation, RMSNorm patching, LM head padding, mask
construction, KV cache update helpers, and a model-agnostic generate loop.
Per-model adapters import from this module and provide only model-specific
compiled block functions.
"""

import functools
import importlib
import inspect
import math
import os
import time
import warnings
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy import factorint
from transformers import GenerationConfig, PretrainedConfig, PreTrainedModel
from transformers.generation import (
    GenerateDecoderOnlyOutput,
    RepetitionPenaltyLogitsProcessor,
)
from transformers.generation.streamers import BaseStreamer
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils.generic import can_return_tuple
from transformers.utils.output_capturing import (
    resolve_hidden_states_indices,
    selected_hidden_states,
)

from hf_adapters import bench_spec

# ---------------------------------------------------------------------------
# Per-instance method overrides without reference cycles
# ---------------------------------------------------------------------------
#
# Per-instance method overrides that do not keep their owner alive.
#
# The adapters replace methods on individual modules (``model.generate``,
# ``module.forward``, ...). ``obj.name = MethodType(fn, obj)`` stores a bound
# method that strongly references ``obj`` in ``obj.__dict__``: a reference cycle.
# Such an object is never freed by reference counting, only by a later cyclic
# ``gc.collect()``. For a model on Spyre, that keeps every weight resident after
# the last user reference is gone, and the next model load then runs out of
# device memory.
#
# :func:`bind_method` stores a closure that holds only a weak reference to
# ``obj``. Calls and ``inspect.signature`` behave like the bound method, and
# ``torch.compile`` compiles a function shared by many patched modules once.


def _weakly_bound(func: Callable[..., Any], obj: object) -> Callable[..., Any]:
    """Return ``func`` bound to ``obj`` through a weak reference.

    A closure, not a callable object, so that ``torch.compile`` guards on its
    code rather than on each instance. A function compiled once for many layers
    then does not recompile per layer.
    """
    owner = weakref.ref(obj)
    # A ``functools.partial`` has no ``__qualname__``; name the function it wraps.
    target = func.func if isinstance(func, functools.partial) else func
    name = getattr(target, "__qualname__", repr(func))

    def bound(*args: Any, **kwargs: Any) -> Any:
        self = owner()
        if self is None:
            raise ReferenceError(f"{name} was called after its owner was freed")
        return func(self, *args, **kwargs)

    functools.update_wrapper(bound, func)
    signature = inspect.signature(func)
    setattr(
        bound,
        "__signature__",
        signature.replace(parameters=list(signature.parameters.values())[1:]),
    )
    setattr(bound, "__func__", func)
    setattr(bound, "_spyre_owner", owner)
    return bound


def bind_method(obj: object, name: str, func: Callable[..., Any]) -> None:
    """Set ``obj.<name>`` to ``func`` bound to ``obj`` without a reference cycle."""
    setattr(obj, name, _weakly_bound(func, obj))


def weak_method(obj: object, name: str) -> Callable[..., Any]:
    """Return the current ``obj.<name>`` without a strong reference to ``obj``.

    Use it when a wrapper stored on ``obj`` calls the method it replaces. A
    plain ``original = obj.forward`` creates a bound method that references
    ``obj``, and the wrapper's closure then forms a cycle through it.
    """
    method: Callable[..., Any] = getattr(obj, name)
    owner = getattr(method, "_spyre_owner", None)
    if owner is not None and owner() is obj:
        return method
    func = getattr(method, "__func__", None)
    if func is not None and getattr(method, "__self__", None) is obj:
        return _weakly_bound(func, obj)
    return method


# Rank-aware device for multi-Spyre (tensor-parallel) runs. torchrun sets
# LOCAL_RANK before this module is imported, so each process binds to its local
# AIU. Single-device runs get spyre:0. The conftest CPU-patch overwrites this to
# "cpu" for CPU tests.
DEVICE = f"spyre:{os.getenv('LOCAL_RANK', '0')}"
BLOCK_SIZE = 64  # Spyre stick size at fp16 (128 bytes / 2 bytes per element)
MOE_TILE: int = 32  # Maximum selected-expert rows per decode tile.

# Keep TP expert shards on CPU until prepare_moe_expert_weights performs their
# split, transpose, padding, and final device transfer. Gemma experts live
# directly under each layer; Qwen experts live under its MLP.
SPYRE_TP_CPU_STAGED_MODULES: set[str] = {
    "model.layers.*.experts.gate_up_proj",
    "model.layers.*.experts.down_proj",
    "model.language_model.layers.*.experts.gate_up_proj",
    "model.language_model.layers.*.experts.down_proj",
    "model.layers.*.mlp.experts.gate_up_proj",
    "model.layers.*.mlp.experts.down_proj",
    "model.language_model.layers.*.mlp.experts.gate_up_proj",
    "model.language_model.layers.*.mlp.experts.down_proj",
}


class SpyreUnsupportedModelError(ValueError):
    """Architecture is supported, but this config can't run on Spyre."""


class SpyreUnsupportedFeatureError(ValueError):
    """A Hugging Face API feature is not currently supported on Spyre."""


class SpyreNoAdapterError(ValueError):
    """No Spyre adapter is registered for this model's architecture."""


@dataclass(frozen=True)
class PrefillContext:
    """Explicit chunk execution parameters for a complete-prompt prefill hook.

    ``attention_mask`` passed to the hook covers the first ``chunk_size`` rows.
    Use ``chunks`` to pair each chunk with its mask and cache indices in order.
    """

    chunk_size: int
    build_attention_mask: Callable[[int], torch.Tensor]

    def chunks(
        self,
        padded_len: int,
        first_attention_mask: torch.Tensor,
        *,
        device: str | torch.device,
    ) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
        """Yield prompt slices, masks and global cache indices in write order."""
        for start in range(0, padded_len, self.chunk_size):
            mask = self.build_attention_mask(start) if start else first_attention_mask
            cache_index: torch.Tensor = make_cache_index(start, self.chunk_size, device)
            yield slice(start, start + self.chunk_size), mask, cache_index


@contextmanager
def optional_spyre_config_patch(options: dict[str, Any]) -> Iterator[None]:
    """Apply a torch-spyre config patch when torch-spyre is available."""
    try:
        from torch_spyre._inductor import config as spyre_config
    except ModuleNotFoundError as error:
        if error.name != "torch_spyre":
            raise
        yield
        return

    with spyre_config.patch(options):
        yield


def _move_moe_expert_weight(weight, *, matmul_order=False):
    if not str(DEVICE).startswith("spyre"):
        return weight

    from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

    if matmul_order:
        from torch_spyre._C import (
            SpyreTensorLayout,
            copy_tensor,
            get_elem_in_stick,
            spyre_empty_with_layout,
        )

        weight = weight.contiguous()
        stick = get_elem_in_stick(weight.dtype)
        if weight.shape[-1] % stick:
            raise ValueError(
                f"MoE expert weight free dim {weight.shape[-1]} must span whole "
                f"{stick}-element sticks."
            )
        layout = SpyreTensorLayout(
            list(weight.shape), list(weight.stride()), weight.dtype, [1, 0, 2]
        )
        moved = spyre_empty_with_layout(
            weight.size(),
            weight.stride(),
            weight.dtype,
            layout,
            device=torch.device(DEVICE),
        )
        copy_tensor(weight, moved, non_blocking=False)
        return moved
    moved = dma_moe_expert_weight_to_spyre(weight, device=DEVICE)
    return moved if moved is not None else weight.to(DEVICE)


def derive_moe_chunks(hidden, top_k, stick, max_cores=None, override=None):
    """Choose the fewest stick-legal hidden chunks that fill the most cores.

    The gathered decode kernel splits work only across its ``top_k * chunks``
    entries. A core holds ``top_k * hidden * intermediate / cores_used`` weight
    elements whatever the chunk count, so the split that fills the most cores
    also has the smallest per-core working set. ``SPYRE_MOE_CHUNKS`` overrides
    the selection when set.
    """
    if override is None:
        raw = os.getenv("SPYRE_MOE_CHUNKS")
        override = int(raw) if raw is not None else None
    if hidden <= 0 or top_k <= 0 or stick <= 0:
        raise ValueError(
            "MoE chunk selection requires positive dimensions, top_k, and stick size"
        )
    if hidden % stick:
        raise ValueError(
            f"Spyre MoE hidden size {hidden} must be a multiple of "
            f"{stick}-element sticks."
        )
    if override is not None:
        if override <= 0:
            raise ValueError(f"SPYRE_MOE_CHUNKS must be positive, got {override}")
        if hidden % (override * stick):
            raise ValueError(
                f"SPYRE_MOE_CHUNKS={override} requires hidden size {hidden} to split "
                f"into {override} whole {stick}-element-stick chunks."
            )
        return override

    if max_cores is None:
        # Only the core-count derivation needs torch_spyre; the override path
        # above returns without it, keeping CPU-lane callers import-clean.
        try:
            from torch_spyre._inductor import config as spyre_config
        except ImportError as e:
            raise ImportError(
                "Deriving MoE decode chunks from the Spyre core count requires "
                "torch_spyre; pass max_cores= or set SPYRE_MOE_CHUNKS to run "
                "without it."
            ) from e
        max_cores = spyre_config.sencores
    if max_cores <= 0:
        raise ValueError(
            f"MoE chunk selection requires at least one core, got {max_cores}"
        )

    hidden_sticks = hidden // stick
    best_cores, best_chunks = 0, 1
    for chunks in range(1, hidden_sticks + 1):
        if hidden_sticks % chunks:
            continue
        entries = top_k * chunks
        cores_used = max(
            split
            for split in range(1, min(entries, max_cores) + 1)
            if entries % split == 0
        )
        if cores_used > best_cores:
            best_cores, best_chunks = cores_used, chunks
    return best_chunks


def moe_chunk_entry_constants(chunks):
    """fp32 scale ``[1, 1, 1]`` and offsets ``[1, chunks, 1]`` of entry ``e*chunks+c``.

    Region inputs rather than in-graph scalars, so the compiled decode needs no
    per-call constants; the size-1 stick dim lets them broadcast against the
    widened fp32 expert index. Moved to the Spyre device once at load.
    """
    scale = torch.full((1, 1, 1), float(chunks), dtype=torch.float32)
    offsets = torch.arange(chunks, dtype=torch.float32).reshape(1, chunks, 1)
    if str(DEVICE).startswith("spyre"):
        scale, offsets = scale.to(DEVICE), offsets.to(DEVICE)
    return scale, offsets


def _moe_decode_weight_view(pool, chunks, *, down=False):
    """Interpret one persistent expert stack as expert-major decode chunks.

    On Spyre the view reinterprets the pool's storage; on CPU it is a reshape
    (and, for the down pool, a permute) that copies.
    """
    experts, contract, free = pool.shape
    if not str(DEVICE).startswith("spyre"):
        if down:
            if free % chunks:
                raise ValueError(
                    f"MoE down pool free dim {free} must divide into {chunks} chunks"
                )
            return (
                pool.reshape(experts, contract, chunks, free // chunks)
                .permute(0, 2, 1, 3)
                .reshape(experts * chunks, contract, free // chunks)
            )
        if contract % chunks:
            raise ValueError(
                f"MoE gate/up contract dim {contract} must divide into "
                f"{chunks} chunks"
            )
        return pool.reshape(experts * chunks, contract // chunks, free)

    from torch_spyre._C import (
        SpyreTensorLayout,
        get_device_dtype,
        get_elem_in_stick,
        get_spyre_tensor_layout,
        reinterpret_tensor_with_layout,
    )

    stick = get_elem_in_stick(pool.dtype)

    def check_pool_layout(expected):
        actual = get_spyre_tensor_layout(pool)
        if (actual.device_size, actual.stride_map) != (
            expected.device_size,
            expected.stride_map,
        ):
            raise RuntimeError(
                f"MoE pool device layout {actual.device_size} / {actual.stride_map} "
                f"differs from the {expected.device_size} / {expected.stride_map} "
                "its decode chunk view reinterprets."
            )

    if down:
        if free % chunks:
            raise ValueError(
                f"MoE down pool free dim {free} must divide into {chunks} chunks"
            )
        size = [experts * chunks, contract, free // chunks]
        stride = [contract * size[-1], size[-1], 1]
        layout = SpyreTensorLayout(size, stride, pool.dtype, [1, 0, 2])
        # The persistent down pool must sit in matmul order: the H sticks are
        # outer to M, so chunking H preserves flat physical order.
        check_pool_layout(
            SpyreTensorLayout(
                list(pool.shape), list(pool.stride()), pool.dtype, [1, 0, 2]
            )
        )
    else:
        if contract % chunks:
            raise ValueError(
                f"MoE gate/up contract dim {contract} must divide into "
                f"{chunks} chunks"
            )
        size = [experts * chunks, contract // chunks, free]
        stride = [size[1] * free, free, 1]
        layout = SpyreTensorLayout(
            [size[0], size[1], free // stick, stick],
            [stride[0], stride[1], stick, 1],
            get_device_dtype(pool.dtype),
            valid_elements={(0,): size[0], (1,): size[1], (2, 3): free},
        )
        # The persistent gate/up pools must sit in gather order: contract is
        # outer to the free-dim sticks, so chunking it preserves flat order.
        check_pool_layout(
            SpyreTensorLayout(
                [experts, contract, free // stick, stick],
                [contract * free, free, stick, 1],
                get_device_dtype(pool.dtype),
                valid_elements={(0,): experts, (1,): contract, (2, 3): free},
            )
        )
    return reinterpret_tensor_with_layout(pool, size, stride, 0, layout)


def _move_moe_fp8_expert_weight(weight):
    """Upload an FP8 ``[E, C, F]`` expert pool, expert-major, in QFP8CH sticks.

    Like ``quantization._fp8_to_spyre`` (torch-spyre issue 3033): a host FP8
    tensor copied to Spyre lands in the STANDARD arrangement, which the
    device's ``fp8todl16`` misreads, so a QFP8CH tensor is allocated with the
    device quantize op and the host bytes are copied into it.

    The quantize op lays a 3-D ``[E, C, F]`` tensor out as
    ``[C, F/128, E, 128]`` — the experts interleaved stick by stick — so a
    decode gather of one expert reads sticks spread over the whole pool
    (~4x slower than the expert-major bf16 pools). Allocated as
    ``[1, E*C, F]`` instead it is ``[E*C, F/128, 1, 128]``, whose bytes are
    exactly the expert-major ``[E, C, F/128, 128]`` the bf16 pools use; the
    pool is then reinterpreted as ``[E, C, F]`` with that layout (no copy).
    torch-spyre's host copy cannot shuffle QFP8CH into the expert-major layout
    directly ("Unable to determine the stick dimension").
    """
    if not str(DEVICE).startswith("spyre"):
        return weight
    from torch_spyre._C import (
        ElementArrangement,
        SpyreTensorLayout,
        get_spyre_tensor_layout,
        reinterpret_tensor_with_layout,
    )

    from hf_adapters.quantization import _spyre_qfp8ch_alloc

    experts, contract, free = weight.shape
    fp8_stick = 128
    if free % fp8_stick:
        raise ValueError(
            f"FP8 expert pool free dim {free} must span whole {fp8_stick}-element "
            "FP8 sticks"
        )
    flat_shape = (1, experts * contract, free)
    zeros = torch.zeros(flat_shape, dtype=torch.float16, device=DEVICE)
    one = torch.ones((), dtype=torch.float16, device=DEVICE)
    flat = _spyre_qfp8ch_alloc()(zeros, one)
    del zeros
    if flat.dtype != weight.dtype:
        raise ValueError(
            f"Spyre FP8 tensors are {flat.dtype}; the experts store {weight.dtype}"
        )
    flat_layout = get_spyre_tensor_layout(flat)
    expected_flat = [experts * contract, free // fp8_stick, 1, fp8_stick]
    if list(flat_layout.device_size) != expected_flat:
        raise RuntimeError(
            f"FP8 expert pool allocated as {list(flat_layout.device_size)}, expected "
            f"{expected_flat}; the expert-major reinterpretation would misread it"
        )
    flat.copy_(weight.contiguous().reshape(flat_shape))
    layout = SpyreTensorLayout(
        [experts, contract, free // fp8_stick, fp8_stick],
        [contract * free, free, fp8_stick, 1],
        flat_layout.device_dtype,
        {(0,): experts, (1,): contract, (2, 3): free},
        ElementArrangement.QFP8CH,
    )
    return reinterpret_tensor_with_layout(
        flat, [experts, contract, free], [contract * free, free, 1], 0, layout
    )


def _pad_last(t, pad, value):
    """Pad the last dim of ``t`` (FP8 through its byte view) with ``value``."""
    if not pad:
        return t
    if t.dtype.itemsize == 1 and t.is_floating_point():
        raw = F.pad(t.view(torch.uint8), (0, pad), value=0)  # byte 0 is +0.0
        return raw.view(t.dtype)
    return F.pad(t, (0, pad), value=value)


def _prepare_fp8_moe_expert_weights(experts, fp8, pad_to_multiple):
    """FP8 counterpart of ``prepare_moe_expert_weights`` (one decode chunk).

    Gate/up become FP8 ``[E, H, I]`` and down FP8 ``[E, I, H]`` pools (the
    dense path's transposed, matmul-ready shapes); each gets an fp16
    ``[E, 1, F]`` scale pool, one scale per output channel, which the expert
    loops gather with the expert and multiply into the converted tile.
    """
    inter = fp8.intermediate_size
    pad = (-inter) % pad_to_multiple if pad_to_multiple is not None else 0
    # Back to the stock experts class: its dequantize-on-access
    # gate_up_proj / down_proj properties would shadow the pools set below.
    experts.__class__ = experts.__class__.__mro__[1]

    def scale_pool(scale, value_pad):
        pool = scale[:, None, :].to(torch.float16)
        return _move_moe_expert_weight(_pad_last(pool, value_pad, 1.0))

    gate = _pad_last(fp8.gate_up[:, :inter].transpose(1, 2).contiguous(), pad, 0)
    up = _pad_last(fp8.gate_up[:, inter:].transpose(1, 2).contiguous(), pad, 0)
    down = fp8.down.transpose(1, 2).contiguous()
    if pad:
        # Zero rows for the padded gate/up channels, as in the dense path.
        down = torch.cat(
            [
                down.view(torch.uint8),
                down.new_zeros(down.shape[0], pad, down.shape[2]).view(torch.uint8),
            ],
            dim=1,
        ).view(down.dtype)
    experts.gate_proj = _move_moe_fp8_expert_weight(gate)
    experts.up_proj = _move_moe_fp8_expert_weight(up)
    experts.down_proj = _move_moe_fp8_expert_weight(down)
    experts.gate_scale = scale_pool(fp8.gate_up_scale[:, :inter], pad)
    experts.up_scale = scale_pool(fp8.gate_up_scale[:, inter:], pad)
    experts.down_scale = scale_pool(fp8.down_scale, 0)
    experts.decode_gate_proj = experts.gate_proj
    experts.decode_up_proj = experts.up_proj
    experts.decode_down_proj = experts.down_proj
    experts.decode_chunk_scale, experts.decode_chunk_offsets = (
        moe_chunk_entry_constants(1)
    )
    if str(DEVICE).startswith("spyre"):
        # The card holds the pools now; drop the host bytes.
        fp8.release_host()


def _dequantize_expert_tile(weight, scale, dtype):
    """FP8 expert tile -> ``dtype``: FP8 -> fp16, times the fp16 scale, cast.

    Same order as ``SpyreFP8Linear`` on the card (Spyre has no float32). The
    multiply stays in fp16: bf16 x fp16 would promote to float32.
    """
    return (weight.to(torch.float16) * scale.to(torch.float16)).to(dtype)


def moe_expert_scales(experts):
    """``(gate, up, down)`` FP8 scale pools of prepared experts, or Nones."""
    return tuple(getattr(experts, f"{p}_scale", None) for p in ("gate", "up", "down"))


def prepare_moe_expert_weights(
    experts, *, pad_to_multiple=None, decode_chunks=1, fp8_experts=False
):
    """Split, transpose, pad, and move persistent MoE weights in place.

    Experts converted by ``fp8_mode="weight_only"`` keep FP8 pools plus scale
    pools (``moe_expert_scales``) when the adapter passes ``fp8_experts=True``
    — it then must hand those scales to the expert loops — and one decode
    chunk is used. Otherwise they fall back to the dequantized weights.
    """
    fp8 = getattr(experts, "_spyre_fp8_experts", None)
    if fp8 is not None:
        if fp8_experts and decode_chunks == 1:
            _prepare_fp8_moe_expert_weights(experts, fp8, pad_to_multiple)
            return
        reason = (
            f"decode_chunks={decode_chunks}"
            if fp8_experts
            else "this adapter does not pass expert scales yet"
        )
        warnings.warn(
            f"FP8 experts not kept in FP8 ({reason}); this layer's experts run "
            "dequantized.",
            stacklevel=2,
        )
        gate_up, down = fp8.dense_gate_up(), fp8.dense_down()
        experts.__class__ = experts.__class__.__mro__[1]
        del experts._spyre_fp8_experts
        experts.gate_up_proj = nn.Parameter(gate_up, requires_grad=False)
        experts.down_proj = nn.Parameter(down, requires_grad=False)
    if decode_chunks != 1:
        hidden_size = experts.gate_up_proj.shape[-1]
        if (
            pad_to_multiple is None
            or hidden_size % decode_chunks
            or (hidden_size // decode_chunks) % pad_to_multiple
        ):
            raise ValueError("MoE decode chunks must each span whole hidden sticks")
    gate_up = experts.gate_up_proj.detach()
    del experts.gate_up_proj

    intermediate_size = gate_up.shape[1] // 2
    intermediate_pad = (
        (-intermediate_size) % pad_to_multiple if pad_to_multiple is not None else 0
    )
    gate = gate_up[:, :intermediate_size].transpose(1, 2).contiguous()
    if intermediate_pad:
        gate = F.pad(gate, (0, intermediate_pad))
    experts.gate_proj = _move_moe_expert_weight(gate)
    if decode_chunks != 1:
        experts.decode_gate_proj = _moe_decode_weight_view(
            experts.gate_proj, decode_chunks
        )
    else:
        # One chunk: the persistent pools are the decode views, and the
        # whole-expert for_each_tile path consumes them directly.
        experts.decode_gate_proj = experts.gate_proj
    del gate

    up = gate_up[:, intermediate_size:].transpose(1, 2).contiguous()
    if intermediate_pad:
        up = F.pad(up, (0, intermediate_pad))
    experts.up_proj = _move_moe_expert_weight(up)
    if decode_chunks != 1:
        experts.decode_up_proj = _moe_decode_weight_view(experts.up_proj, decode_chunks)
    else:
        experts.decode_up_proj = experts.up_proj
    del up
    del gate_up

    down = experts.down_proj.detach().transpose(1, 2).contiguous()
    del experts.down_proj
    if intermediate_pad:
        # Match the zero-padded local gate/up channels. The added down rows are
        # zero, so each rank's partial output is unchanged before TP all-reduce.
        down = F.pad(down, (0, 0, 0, intermediate_pad))
    experts.down_proj = _move_moe_expert_weight(down, matmul_order=decode_chunks != 1)
    if decode_chunks != 1:
        experts.decode_down_proj = _moe_decode_weight_view(
            experts.down_proj, decode_chunks, down=True
        )
        experts.decode_chunk_scale, experts.decode_chunk_offsets = (
            moe_chunk_entry_constants(decode_chunks)
        )
    else:
        experts.decode_down_proj = experts.down_proj
        experts.decode_chunk_scale, experts.decode_chunk_offsets = (
            moe_chunk_entry_constants(1)
        )


def moe_topk(probabilities, top_k):
    """Select experts, widening singleton inputs for Spyre's top-k lowering."""
    tokens = probabilities.shape[0]
    topk_input = (
        probabilities.expand(2, -1).contiguous() if tokens == 1 else probabilities
    )
    weights, expert_indices = torch.topk(topk_input, top_k, dim=-1)
    return weights[:tokens], expert_indices[:tokens]


def moe_decode_selected_experts(
    x,
    weights,
    expert_indices,
    gate,
    up,
    down,
    top_k,
    tile,
    stick_size,
    activation,
    per_expert_scale_stick=None,
    decode_chunks=1,
    chunk_scale=None,
    chunk_offsets=None,
    weight_scales=None,
):
    """Gather selected experts and combine their decode outputs.

    ``weight_scales`` — ``(gate, up, down)`` fp16 ``[E, 1, F]`` pools of FP8
    experts (``moe_expert_scales``): each gathered FP8 expert is converted
    and multiplied by its scale inside the tile, before its matmul.
    """
    if weight_scales is not None and all(s is None for s in weight_scales):
        weight_scales = None
    if weight_scales is not None and decode_chunks != 1:
        raise ValueError("FP8 expert scales need decode_chunks=1")
    if activation not in ("silu", "gelu_tanh"):
        raise ValueError(f"unsupported MoE activation: {activation!r}")

    T, H = x.shape
    if x.device.type == "spyre":
        from torch_spyre._inductor.wsr import for_each_tile

        # Widen topk's fp16 indices onto a stick before converting them to the
        # device's int32 gather indices. Chunked decode addresses expert-major
        # entries in flattened (token, selected expert) order.
        # Every lane holds the index, so take it as the max over the stick: the
        # float32 holds each pair of sticks in an interleaved order, and a
        # reduction reads it whole where a slice would split a pair.
        if decode_chunks == 1:
            # The layout pass inserts the restickify.
            index_stick = (
                expert_indices[..., None].expand(T, top_k, stick_size).contiguous()
            )
            # FP8 pools are QFP8CH: the gather accepts only one non-STANDARD
            # operand, and the fp32 widening leaves the index DL16_TO_FP32.
            # An fp16 widening keeps it STANDARD (expert ids < 2048 are exact).
            index_stick = index_stick.to(
                torch.float16 if weight_scales is not None else torch.float32
            )
            index_address = index_stick.amax(-1, keepdim=True).to(torch.int32)
            expert_indices = index_address[..., 0]
        else:
            expert_fp32 = (
                expert_indices.reshape(T * top_k, 1)
                .expand(T * top_k, stick_size)
                .contiguous()
                .to(torch.float32)
            )
            expert_indices = expert_fp32.amax(-1).to(torch.int32)
    else:
        index_address = None
        if decode_chunks == 1:
            index_address = expert_indices[..., None]
        else:
            # The chunked entry math reads the widened fp32 index regardless
            # of device; only the spyre gather needs the int32 conversion.
            expert_fp32 = (
                expert_indices.reshape(T * top_k, 1)
                .expand(T * top_k, stick_size)
                .contiguous()
                .to(torch.float32)
            )
            expert_indices = expert_indices.reshape(T * top_k)

    rows = T * top_k
    intermediate = gate.shape[-1]
    if decode_chunks == 1:
        inputs = x[:, None, :].expand(T, top_k, H).contiguous().reshape(rows, 1, H)
        indices = index_address.reshape(rows, -1)

        def expert_body(_, tiles):
            inputs, indices, gate, up, down = tiles[:5]
            selected = indices[:, 0]
            selected_gate = gate[selected]
            selected_up = up[selected]
            selected_down = down[selected]
            if len(tiles) > 5:
                gate_scale, up_scale, down_scale = tiles[5:]
                selected_gate = _dequantize_expert_tile(
                    selected_gate, gate_scale[selected], inputs.dtype
                )
                selected_up = _dequantize_expert_tile(
                    selected_up, up_scale[selected], inputs.dtype
                )
                selected_down = _dequantize_expert_tile(
                    selected_down, down_scale[selected], inputs.dtype
                )

            gate_out = torch.bmm(inputs, selected_gate)
            up_out = torch.bmm(inputs, selected_up)
            if activation == "silu":
                activated = F.silu(gate_out) * up_out
            else:
                activated = F.gelu(gate_out, approximate="tanh") * up_out
            return None, torch.bmm(activated, selected_down)

        operands = (inputs, indices, gate, up, down)
        if weight_scales is not None:
            operands = (*operands, *weight_scales)
        if x.device.type == "spyre":
            # Gather weights inside each tile so only its selected experts are
            # materialized. Use a divisor of rows: for_each_tile needs full tiles.
            _, expert_out = for_each_tile(
                expert_body,
                operands,
                dims=(0, 0) + (None,) * (len(operands) - 2),
                tile_size=math.gcd(rows, tile),
                out_dim=0,
            )
        else:
            _, expert_out = expert_body(None, operands)

        expert_out = expert_out * weights.reshape(rows, 1, 1)
        if per_expert_scale_stick is not None:
            expert_scale = per_expert_scale_stick[expert_indices][..., :1]
            expert_out = expert_out * expert_scale.reshape(rows, 1, 1)
        return expert_out.reshape(T, top_k, H).sum(dim=1)

    # Chunked decode: shares expert-major weight chunks across decode steps.
    # Entry e*chunks+c selects chunk c of expert e, in (row, chunk) order.
    # Broadcasting the widened expert index against the [1, chunks, 1] device
    # offsets -- not a cat of per-chunk index tensors -- keeps the region one
    # kernel without per-call constants (the cat version splits into
    # chunks+1 kernels whose launch cost outweighs the narrower slices at
    # small TP shards).
    if H % decode_chunks or H // decode_chunks % stick_size:
        raise ValueError("MoE decode hidden chunks must span whole sticks")
    slice_rows = H // decode_chunks
    if (
        gate.shape[1:] != (slice_rows, intermediate)
        or up.shape != gate.shape
        or down.shape != (gate.shape[0], intermediate, slice_rows)
    ):
        raise ValueError("MoE decode weights must be expert-major chunks")

    if chunk_scale is None or chunk_offsets is None:
        # CPU callers and ad-hoc regions build the broadcast constants here.
        chunk_scale = torch.full((1, 1, 1), float(decode_chunks))
        chunk_offsets = torch.arange(decode_chunks, dtype=torch.float32).reshape(
            1, decode_chunks, 1
        )
    # The widened fp32 index is [rows, stick]; the constants broadcast to
    # [rows, chunks, stick] so entries cover every (row, chunk) pair.
    entries = (expert_fp32[:, None, :] * chunk_scale + chunk_offsets).reshape(
        rows * decode_chunks, stick_size
    )
    slice_index = entries.amax(-1).to(torch.int32)
    inputs = (
        x.reshape(T, 1, decode_chunks, slice_rows)
        .expand(T, top_k, decode_chunks, slice_rows)
        .contiguous()
        .reshape(rows * decode_chunks, 1, slice_rows)
    )
    gate_out = torch.bmm(
        inputs,
        gate[slice_index].reshape(rows * decode_chunks, slice_rows, intermediate),
    )
    up_out = torch.bmm(
        inputs,
        up[slice_index].reshape(rows * decode_chunks, slice_rows, intermediate),
    )
    # Sum the gate/up partial products over the contiguous chunk axis
    # before the activation, matching the persistent form's rounding.
    gate_out = gate_out.reshape(rows, decode_chunks, 1, intermediate).sum(dim=1)
    up_out = up_out.reshape(rows, decode_chunks, 1, intermediate).sum(dim=1)

    if activation == "silu":
        activated = F.silu(gate_out) * up_out
    else:
        activated = F.gelu(gate_out, approximate="tanh") * up_out
    # Output chunk c of every row is the c-th hidden slice, so the down
    # parts reshape in place instead of concatenating.
    act_rep = (
        activated[:, None]
        .expand(rows, decode_chunks, 1, intermediate)
        .reshape(rows * decode_chunks, 1, intermediate)
    )
    parts = torch.bmm(
        act_rep,
        down[slice_index].reshape(rows * decode_chunks, intermediate, slice_rows),
    )
    expert_out = parts.reshape(T, top_k, H)
    expert_out = expert_out * weights[..., None]
    if per_expert_scale_stick is not None:
        expert_scale = per_expert_scale_stick[expert_indices][:, :1].reshape(
            T, top_k, 1
        )
        expert_out = expert_out * expert_scale
    return expert_out.sum(dim=1)


@contextmanager
def named_moe_prefill_inputs(x, gate, up, down):
    """Keep the prefill token work division attached to its eager inputs.

    The expert loop's ``work_div={"T": 32}`` needs these names to resolve to
    the token axis. Without them the compiler can leave most cores idle.
    Accept flattened [T, H] or batched [B, T, H] inputs. Keep batch and sequence
    names separate so flattening them for the expert loop and restoring the
    batch shape both preserve dimension propagation.
    """
    if x.device.type != "spyre":
        yield
        return

    named_dims = importlib.import_module(
        "torch_spyre._inductor.wsr.propagate_named_dims"
    )
    batch, tokens, _ = (1, *x.shape) if x.ndim == 2 else x.shape
    input_names = ("T", "H") if x.ndim == 2 else ("B", "T", "H")
    experts, hidden, intermediate = gate.shape
    try:
        for name, extent in (
            ("B", batch),
            ("E", experts),
            ("T", tokens),
            ("H", hidden),
            ("M", intermediate),
        ):
            named_dims.declare_tensor_dim(name, extent)
        named_dims.name_tensor_dims(
            x, [name for name, size in zip(input_names, x.shape) if size != 1]
        )
        named_dims.name_tensor_dims(gate, ["E", "H", "M"])
        named_dims.name_tensor_dims(up, ["E", "H", "M"])
        named_dims.name_tensor_dims(down, ["E", "M", "H"])
        yield
    finally:
        # Compilation consumes these globals; a cache hit does not.
        named_dims.reset()


def moe_prefill_all_experts(
    x, routing_weight, gate, up, down, activation, weight_scales=None
):
    """Evaluate every expert and sum its routed prefill output.

    ``weight_scales``: see ``moe_decode_selected_experts`` (FP8 experts are
    converted and scaled one expert tile at a time).
    """
    if activation not in ("silu", "gelu_tanh"):
        raise ValueError(f"unsupported MoE activation: {activation!r}")
    if weight_scales is not None and all(s is None for s in weight_scales):
        weight_scales = None

    if x.device.type == "spyre":
        from torch_spyre._inductor.propagate_hints import spyre_hint
        from torch_spyre._inductor.wsr import for_each_tile

        route = routing_weight.permute(1, 0, 2).contiguous().clone()

        def expert_body(acc, tiles):
            x, route_tile, gate_tile, up_tile, down_tile = tiles[:5]
            if len(tiles) > 5:
                gate_s, up_s, down_s = tiles[5:]
                gate_tile = _dequantize_expert_tile(gate_tile, gate_s, x.dtype)
                up_tile = _dequantize_expert_tile(up_tile, up_s, x.dtype)
                down_tile = _dequantize_expert_tile(down_tile, down_s, x.dtype)
            gate_out = torch.matmul(x, gate_tile)
            up_out = torch.matmul(x, up_tile)
            if activation == "silu":
                activated = F.silu(gate_out) * up_out
            else:
                activated = F.gelu(gate_out, approximate="tanh") * up_out
            down_out = torch.matmul(activated, down_tile)
            return acc + (down_out * route_tile).squeeze(0), None

        operands = (x, route, gate, up, down)
        if weight_scales is not None:
            operands = (*operands, *weight_scales)
        with spyre_hint(work_div={"T": 32}):
            result, _ = for_each_tile(
                expert_body,
                operands,
                dims=(None,) + (0,) * (len(operands) - 1),
                tile_size=1,
                init=torch.zeros_like(x),
            )
        return result

    if weight_scales is not None:
        gate, up, down = (
            _dequantize_expert_tile(w, scale, x.dtype)
            for w, scale in zip((gate, up, down), weight_scales)
        )
    gate_out = torch.matmul(x.unsqueeze(0), gate)
    up_out = torch.matmul(x.unsqueeze(0), up)
    if activation == "silu":
        activated = F.silu(gate_out) * up_out
    else:
        activated = F.gelu(gate_out, approximate="tanh") * up_out
    down_out = torch.matmul(activated, down)
    route = routing_weight.permute(1, 0, 2)
    return (down_out * route).sum(dim=0)


def assert_spyre_dimensions(
    config: PretrainedConfig,
    model_name: str,
    *,
    config_names: tuple[str, ...] = (),
    padded_dimensions: tuple[str, ...] = (),
) -> None:
    """Reject stick-misaligned dimensions that the adapter does not pad.

    The Spyre compiler lays tensors out in ``BLOCK_SIZE``-element sticks.
    Matmuls over a dimension that is not a multiple of ``BLOCK_SIZE`` produce
    stick index expressions it can't lower (e.g. ``floor(d2/320)`` for a 312-wide
    dim), surfacing as a cryptic ``Unsupported stick expression`` deep in
    ``torch.compile``. This covers both sub-stick dims (e.g. ``hidden_size=8``)
    and misaligned ones (e.g. ``hidden_size=312``).

    ``head_dim`` is not checked — adapters auto-pad it to a stick boundary (see
    ``prepare_rope_and_heads`` / ``hf_bert.prepare_for_spyre``). Callers can
    declare other dimensions padded during preparation via
    ``padded_dimensions``, using the canonical names below. All remaining
    dimensions must already be stick-aligned.

    Checks ``hidden_size`` (falling back to DistilBERT's ``dim``) and
    ``intermediate_size`` (falling back to DistilBERT's ``hidden_dim``).
    By default, composite configs use their text config. ``config_names``
    selects named sub-config attributes to validate instead, applying the
    same padding allowances to each and identifying the sub-config in errors.
    """
    if config_names:
        for config_name in config_names:
            sub_config: object = getattr(config, config_name, None)
            if not isinstance(sub_config, PretrainedConfig):
                raise ValueError(
                    f"Model {model_name} has no valid {config_name} configuration"
                )
            assert_spyre_dimensions(
                sub_config,
                f"{model_name} ({config_name})",
                padded_dimensions=padded_dimensions,
            )
        return

    dim_config: PretrainedConfig = text_config(config)
    misaligned: list[tuple[str, int]] = [
        (label, v)
        for label, candidates in (
            ("hidden_size", ("hidden_size", "dim")),
            ("intermediate_size", ("intermediate_size", "hidden_dim")),
        )
        if (
            v := next(
                (
                    getattr(dim_config, f)
                    for f in candidates
                    if getattr(dim_config, f, None) is not None
                ),
                None,
            )
        )
        is not None
        and v % BLOCK_SIZE != 0
        and label not in padded_dimensions
    ]
    if misaligned:
        details = ", ".join(f"{f}={v}" for f, v in misaligned)
        raise SpyreUnsupportedModelError(
            f"Model {model_name} has Spyre-incompatible dimensions: {details} "
            f"(not a multiple of one stick, {BLOCK_SIZE}). The Spyre compiler "
            f"cannot lower matmuls over stick-misaligned dimensions. Each "
            f"dimension that the adapter does not pad must be a multiple of {BLOCK_SIZE}."
        )


def to_default_device_layout(hidden_states: torch.Tensor) -> torch.Tensor:
    """Copy the embedding output into the default Spyre layout.

    The embedding gives layer 0 its input in a different device layout than
    the one each block gives the next layer. Dynamo checks the layout of
    every block input, so layer 0 compiles its own copy of the block. One copy
    into the default layout (the layout every block returns) lets all layers
    use the same compiled block. If the layout is already the default, the
    tensor does not change. Tensors that are not on Spyre are returned as is.
    """
    if hidden_states.device.type != "spyre":
        return hidden_states
    from torch_spyre._C import SpyreTensorLayout  # type: ignore[import-not-found]

    target = SpyreTensorLayout(hidden_states.size(), hidden_states.dtype)
    # ``device_layout=`` is added to Tensor.to by torch-spyre.
    out: torch.Tensor = hidden_states.to(  # type: ignore[call-overload]
        device_layout=target
    )
    return out


def to_batch_outer_layout(
    hidden_states: torch.Tensor, *, copy: bool = False
) -> torch.Tensor:
    """Lay a ``[B, S, H]`` Spyre tensor out with ``B`` outermost.

    The default 3-D layout puts dim 0 innermost, just outside the 64-element
    stick: ``[B, S, H]`` lives on device as ``[S, H/64, B, 64]``. With B > 1
    that interleaves the batch rows one stick apart. A vision tower that runs
    its image crops as the batch (granite-vision: 7 anyres crops of 576
    patches) can then only split work across cores by crop with one-stick
    reads, or keep every crop on every core. The planner picks the latter, a
    plan the backend compiler fails to register-allocate (hf-adapters#947).
    ``[B, H/64, S, 64]`` keeps each crop contiguous, so splitting by crop reads
    whole crops.

    B == 1 tensors, non-3-D tensors and tensors not on Spyre keep their
    layout, so single-image and single-sequence paths are unchanged.

    ``copy=True`` always returns a fresh tensor, in place of the ``.clone()``
    the block loops take between blocks: B > 1 pays one copy (the re-layout),
    not a clone and then a re-layout.
    """
    if (
        hidden_states.device.type != "spyre"
        or hidden_states.dim() != 3
        or hidden_states.shape[0] == 1
    ):
        return hidden_states.clone() if copy else hidden_states
    from torch_spyre._C import SpyreTensorLayout  # type: ignore[import-not-found]

    target = SpyreTensorLayout(
        list(hidden_states.shape),
        list(hidden_states.stride()),
        hidden_states.dtype,
        [1, 0, 2],
    )
    # ``device_layout=`` is added to Tensor.to by torch-spyre. ``copy=`` copies
    # a tensor already in the target layout; ``.clone()`` would reset it to the
    # default layout.
    out: torch.Tensor = hidden_states.to(  # type: ignore[call-overload]
        device_layout=target, copy=copy
    )
    return out


# Fallback wrapper attributes for models that declare no ``base_model_prefix``
# (plain ``nn.Module`` objects, or remote-code ``PreTrainedModel`` subclasses
# that leave it at the empty default).
_BACKBONE_ATTR_FALLBACKS: tuple[str, ...] = (
    "model",
    "gpt_neox",
    "bert",
    "distilbert",
    "mpnet",
    "roberta",
    "transformer",
)


def get_backbone(model: nn.Module) -> Any:
    """Return the transformer backbone of an HF model or task wrapper object.

    Task-specific auto classes (e.g., ``AutoModelForCausalLM``) return a wrapper
    containing a backbone and one or more task heads, while the generic AutoModel
    class may return the backbone directly.

    HF models declare where their backbone lives via ``base_model_prefix``
    (``"model"``, ``"distilbert"``, ``"transformer"``, ...). A wrapper holds the
    backbone at that attribute; a bare backbone does not have it and is its own
    backbone. This mirrors HF's ``PreTrainedModel.base_model`` and, unlike
    guessing by attribute name, does not mistake a bare model's internal
    submodule for a backbone (a bare ``DistilBertModel`` has a ``.transformer``
    layer stack, which a name search would confuse with GPT-2's
    ``model.transformer``).

    Models with no ``base_model_prefix`` fall back to searching
    ``_BACKBONE_ATTR_FALLBACKS`` and returning the first non-``None`` module, or
    ``model`` itself if none is present.

    Multimodal causal-LM wrappers (e.g. Gemma 4's
    ``Gemma4ForConditionalGeneration``) contain an additional nested
    ``language_model`` level beneath that first module. Descend into it when
    present.

    Returns ``Any``: backbones are heterogeneous HF classes, and callers read
    architecture-specific attributes (``layers``, ``embed_tokens``, ...).
    """
    prefix: str = getattr(model, "base_model_prefix", "") or ""
    inner: nn.Module
    if prefix:
        inner = getattr(model, prefix, None) or model
    else:
        inner = next(
            (
                backbone
                for name in _BACKBONE_ATTR_FALLBACKS
                if (backbone := getattr(model, name, None)) is not None
            ),
            model,
        )
    return getattr(inner, "language_model", inner)


def embed_text_tokens(model, input_ids, backbone=None):
    """Embed text token ids. All adapters use this for their token embedding.

    Moves ``input_ids`` to the embedding's device, looks them up in
    ``embed_tokens``, and multiplies by ``embedding_multiplier`` when the
    backbone has one (Granite). Then copies the result into the default Spyre
    layout (see ``to_default_device_layout``), so layer 0 gets its input in the
    same layout as the other layers.

    ``backbone`` defaults to ``get_backbone(model)``. Pass it for models that
    keep ``embed_tokens`` somewhere else (OPT keeps it on ``decoder``).
    """
    if backbone is None:
        backbone = get_backbone(model)
    input_ids = input_ids.to(backbone.embed_tokens.weight.device)
    hidden_states = backbone.embed_tokens(input_ids)
    multiplier = getattr(backbone, "embedding_multiplier", None)
    if multiplier is not None:
        hidden_states = hidden_states * multiplier
    return to_default_device_layout(hidden_states)


def text_config(config):
    """Return the config carrying the text-decoder dims (``hidden_size``,
    ``head_dim``, ``num_hidden_layers``, ...).

    The config-level companion of ``get_backbone``: text-only configs expose
    these directly, while multimodal wrappers (Gemma 3/4, Granite Vision,
    Mistral3) nest them on a ``text_config`` sub-config. Returns whichever holds
    them, so the shared RoPE/KV/head helpers read dims.
    """
    return getattr(config, "text_config", None) or config


def encode_prompts(
    tokenizer,
    prompts,
    *,
    padding_side: str = "left",
    add_generation_prompt: bool = True,
    chat: bool | None = None,
    chat_template_kwargs: dict | None = None,
):
    """Tokenize prompt(s) following the model's canonical input scheme.

    Chat/instruct models use their chat template with one user turn and a
    trailing generation prompt. Base models use the tokenizer directly, which
    preserves the checkpoint's own special-token post-processor. ``chat`` can
    force either behavior; by default, the presence of a chat template decides.
    ``chat_template_kwargs`` passes model-specific options to the chat template.

    Returns a padded ``BatchEncoding`` containing ``input_ids`` and
    ``attention_mask``. A single string is normalized to a one-row batch.
    """
    prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_chat = (tokenizer.chat_template is not None) if chat is None else chat
    if use_chat:
        conversations = [[{"role": "user", "content": p}] for p in prompt_list]
        return tokenizer.apply_chat_template(
            conversations,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            padding_side=padding_side,
            **(chat_template_kwargs or {}),
        )
    return tokenizer(
        prompt_list,
        return_tensors="pt",
        padding=True,
        padding_side=padding_side,
        return_attention_mask=True,
    )


# ---------------------------------------------------------------------------
# RoPE: precompute rotation matrices on CPU
# ---------------------------------------------------------------------------


class PrecomputedRotaryEmbedding(nn.Module):
    """Builds [S, 2, 2, D/2] rotation matrix cache on CPU.

    Returns ``selected_freqs`` [B, L, 2, 2, D/2] on Spyre, indexed by
    position_ids.  The companion ``apply_rope_matmul`` applies the rotation
    without any tensor slicing.

    When ``padded_head_dim`` is set (larger than the native rope dim),
    the rotation matrix is padded with identity entries so that
    ``apply_rope_matmul`` on the full padded head_dim passes through
    non-rotated dimensions unchanged.
    """

    def __init__(self, original_rope: nn.Module, padded_head_dim: Optional[int] = None):
        super().__init__()
        self.original = original_rope
        self.padded_head_dim = padded_head_dim
        self._freq_cache: Optional[torch.Tensor] = None
        self._cached_len = 0
        self._freq_dtype: torch.dtype = torch.float16
        self._frozen = False

    def freeze(self, max_position: int, dtype: torch.dtype) -> None:
        """Prebuild a device-indexed cache for a serving engine's bounded context.

        Call on CPU before device placement. The engine must provide positions
        in [0, max_position); no host synchronization or cache growth occurs in
        forward. Standalone adapters keep the existing CPU-indexed path.
        """
        if self._frozen:
            raise RuntimeError("RoPE cache has already been frozen")
        if max_position <= 0:
            raise ValueError("max_position must be positive")
        self.set_dtype(dtype)
        self._extend_cache(max_position)
        assert self._freq_cache is not None
        cache = self._freq_cache[:max_position].contiguous()
        del self._freq_cache
        self.register_buffer("_freq_cache", cache, persistent=False)
        self._cached_len = max_position
        self._frozen = True

    def set_dtype(self, dtype: torch.dtype) -> None:
        """Switch the freq cache to a different dtype. Called when the model
        is moved to Spyre with a non-fp16 dtype (e.g. bf16 for Mistral)."""
        self._freq_dtype = dtype
        if self._freq_cache is not None:
            self._freq_cache = self._freq_cache.to(dtype)

    def _extend_cache(self, max_len: int):
        if max_len <= self._cached_len:
            return
        target_len = max(max_len, self._cached_len * 2, 2048)
        inv_freq = self.original.inv_freq.to("cpu").float()
        rope_half = inv_freq.shape[0]  # type: ignore[index]
        t = torch.arange(target_len, dtype=inv_freq.dtype)  # type: ignore[arg-type]
        freqs = torch.outer(
            t,
            inv_freq,  # type: ignore[arg-type]
        ).float()  # [S, rope_half] # type: ignore[arg-type]
        scaling = getattr(self.original, "attention_scaling", 1.0)
        rot = torch.stack(
            [
                torch.cos(freqs) * scaling,
                -torch.sin(freqs) * scaling,
                torch.sin(freqs) * scaling,
                torch.cos(freqs) * scaling,
            ],
            dim=1,
        ).view(
            target_len,
            2,
            2,
            rope_half,  # type: ignore[arg-type]
        )  # type: ignore[arg-type]

        if self.padded_head_dim is not None:
            padded_half = self.padded_head_dim // 2
            if padded_half > rope_half:
                pad_half = padded_half - rope_half
                ident = torch.zeros(target_len, 2, 2, pad_half)  # type: ignore[arg-type]
                ident[:, 0, 0, :] = 1.0
                ident[:, 1, 1, :] = 1.0
                rot = torch.cat([rot, ident], dim=-1)

        self._freq_cache = rot.contiguous().to(self._freq_dtype)
        self._cached_len = target_len

    def forward(self, hidden_states, position_ids):
        if self._frozen:
            selected = self._freq_cache.index_select(0, position_ids.flatten())
            return selected.view(*position_ids.shape, *self._freq_cache.shape[1:])
        pos_cpu = position_ids.to("cpu")
        max_pos = int(pos_cpu.max().item()) + 1
        self._extend_cache(max_pos)
        selected = self._freq_cache[pos_cpu]  # [B, L, 2, 2, D/2]
        return selected.to(DEVICE)


def set_rope_dtype(model, dtype: torch.dtype) -> None:
    """Explicitly set the freq-cache dtype on a model's precomputed RoPE.

    ``model._spyre_rope`` is either a single ``PrecomputedRotaryEmbedding``
    (most adapters) or a ``dict``/``nn.ModuleDict`` of them keyed by layer type
    (for different RoPE per sliding/global layer). This applies ``set_dtype`` to
    whichever shape is present.
    """
    rope = getattr(model, "_spyre_rope", None)
    if rope is None:
        return
    ropes = rope.values() if isinstance(rope, (dict, nn.ModuleDict)) else [rope]
    for r in ropes:
        set_dtype = getattr(r, "set_dtype", None)
        if callable(set_dtype):
            set_dtype(dtype)


def _rope_cache_len(model) -> int:
    """Length to pre-build the RoPE rotation cache to (>= any decode position).

    Prefer the model's declared context window; fall back to the
    ``PrecomputedRotaryEmbedding`` default (2048) when no config value is found.
    """
    cfg = model.config
    # Multimodal configs keep the text context window on a nested text_config;
    # check both (the outer config may carry a larger window than the text sub-config).
    objs = [cfg]
    if (inner := text_config(cfg)) is not cfg:
        objs.append(inner)
    candidates = []
    for obj in objs:
        for attr in ("max_position_embeddings", "n_positions", "max_seq_len"):
            v = getattr(obj, attr, None)
            if isinstance(v, int) and v > 0:
                candidates.append(v)
    return max(candidates) if candidates else 2048


def prebuild_rope_cache(model) -> None:
    """Build the precomputed RoPE rotation cache on CPU, before moving to Spyre.

    ``PrecomputedRotaryEmbedding`` builds its rotation-matrix cache lazily on the
    first ``forward``. On Spyre that first call happens *during* a compiled
    device forward, where the cache-construction ops (``arange``/``outer``/
    ``cos``/``sin``/``cat``) get pulled into the graph and silently corrupt the
    result — small GPT-NeoX/Pythia models produce wrong logits from the first
    token. Building the cache here, while still on CPU, keeps those ops out of
    the device graph; ``forward``'s ``_extend_cache`` then early-returns on Spyre
    and only indexes + transfers the prebuilt cache.

    Pre-extends to the model's full context length so ``forward`` never triggers
    an on-device rebuild mid-generation (which would re-introduce the bug).
    """
    rope = getattr(model, "_spyre_rope", None)
    if rope is None:
        return
    target_len = _rope_cache_len(model)
    ropes = rope.values() if isinstance(rope, dict) else [rope]
    for r in ropes:
        if hasattr(r, "_extend_cache"):
            r._extend_cache(target_len)


class InvFreqShim(nn.Module):
    """Minimal ``original_rope`` stand-in for ``PrecomputedRotaryEmbedding``.

    ``PrecomputedRotaryEmbedding`` reads ``.inv_freq`` and ``.attention_scaling``
    off its ``original`` module — the layout of stock HF's ``RotaryEmbedding``,
    which stores a single ``inv_freq`` buffer. Several models instead store one
    ``<layer_type>_inv_freq`` buffer (and, for Gemma, a matching
    ``<layer_type>_attention_scaling``) *per* layer type — sliding vs full
    attention with different theta. To build one ``PrecomputedRotaryEmbedding``
    per layer type, wrap each per-type ``inv_freq`` (+ scaling) in this shim.

    The ``inv_freq`` length equals ``head_dim / 2`` for that layer type;
    ``PrecomputedRotaryEmbedding`` derives the rotation-matrix width from it.

    ``attention_scaling`` defaults to ``1.0`` (the "default" RoPE type, e.g.
    ModernBERT, where no post-scaling is applied); pass the model's per-type
    scaling for RoPE types that use it.
    """

    def __init__(self, inv_freq, attention_scaling=1.0):
        super().__init__()
        self.register_buffer("inv_freq", inv_freq.clone(), persistent=False)
        self.attention_scaling = attention_scaling


def reject_dynamic_rope(rotary_emb: nn.Module, model_name: str) -> None:
    """Raise if ``rotary_emb`` recomputes its frequencies per sequence length.

    ``PrecomputedRotaryEmbedding`` freezes the init-time ``inv_freq``. HF's
    ``dynamic_rope_update`` recomputes it in ``forward`` for ``*dynamic*`` and
    ``longrope`` RoPE types, so the frozen copy would silently diverge past the
    original context length. ``rope_type`` is a string, or a dict keyed by layer
    type for models with per-type RoPE (Gemma 3/4).
    """
    rope_type: str | dict[str, str] = getattr(rotary_emb, "rope_type", "default")
    rope_types: dict[str, str] = (
        rope_type if isinstance(rope_type, dict) else {"": rope_type}
    )
    dynamic: list[str] = sorted(
        f"{layer_type}={kind}" if layer_type else kind
        for layer_type, kind in rope_types.items()
        if "dynamic" in kind or kind == "longrope"
    )
    if dynamic:
        raise SpyreUnsupportedModelError(
            f"{model_name} does not support sequence-length-dependent RoPE "
            f"({', '.join(dynamic)})"
        )


def apply_rope_matmul(x, selected_freqs):
    """Apply RoPE via matmul with [2,2,D/2] rotation matrix. No slicing.

    The stock-HF form ``x*cos + rotate_half(x)*sin`` slices along head_dim;
    that slice form COMPILES on Spyre but mis-lowers to wrong numbers in fp16
    (tracked upstream: torch-spyre/torch-spyre#3133). This matmul form avoids
    the head-dim slice entirely and lowers correctly.

    Args:
        x: [B, H, L, D] — query or key tensor
        selected_freqs: [B, L, 2, 2, D/2] — rotation matrices

    Returns: [B, H, L, D]
    """
    B, H, L, D = x.shape
    half = D // 2
    x_ = x.transpose(1, 2).reshape(B, L, H, 2, half)
    sf = selected_freqs[:, :, None, :, :, :]
    out = sf.mul(x_.unsqueeze(-3)).sum(4, keepdim=True).flatten(3)
    return out.transpose(1, 2)


# ---------------------------------------------------------------------------
# KV cache update (inside compiled graph)
# ---------------------------------------------------------------------------


def kv_cache_update(k, v, key_cache, value_cache, cache_index):
    """Write K/V into the KV cache by indirect scatter along the cache-position dim.

    Args:
        k, v: ``[B, n_kv, n, head_dim]`` — the projections for ``n`` positions.
        key_cache, value_cache: ``[B, n_kv, max_cache_len, head_dim]``, allocated
            by ``allocate_kv_caches`` (which pins a device layout placing the
            cache-position dim at device position 0).
        cache_index: ``[n]`` int64 index tensor — destination positions along the
            cache-position dim. Must contain distinct indices: ``index_copy``
            with duplicates has undefined ordering.

    Writes **in place** and returns the same tensors, ready to hand straight to
    ``scaled_dot_product_attention`` — the logical shape is unchanged, so no view
    or permute is needed on the read side.

    In-place is required, not merely cheaper. The out-of-place ``index_copy``
    allocates a fresh cache per layer per step, and that copy comes back with the
    **default** device layout rather than the pinned one (measured:
    ``[576, 8, 2, 1, 64]`` in, ``[8, 576, 2, 1, 64]`` out). Feeding it to the next
    step's scatter would silently write to the wrong rows (torch-spyre#3705).
    ``index_copy_`` keeps the pin across sequential writes and still compiles to a
    single binary.

    ``cache_index`` is a *tensor*, so its value is not a compile-time constant:
    one compiled binary serves every write position.

    Correctness depends on the pinned device layout: indirect scatter requires the
    indexed dimension at *device* position 0, and torch-spyre does not currently
    validate that for a store — a non-compliant cache is written to the wrong
    rows silently, with no error (torch-spyre#3705). See ``allocate_kv_caches``.

    Every computed position is written: ``cache_index`` has one entry per position
    in ``k``/``v``. Callers decode one token per step, so ``k``/``v`` carry exactly
    the positions to store — there is no separate source-gather step.
    """
    key_cache.index_copy_(2, cache_index, k)
    value_cache.index_copy_(2, cache_index, v)
    return key_cache, value_cache


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def _is_fp8_linear(proj) -> bool:
    from hf_adapters.quantization import SpyreFP8Linear

    return isinstance(proj, SpyreFP8Linear)


def _head_pad_index(n_heads, orig_head_dim, padded_head_dim):
    """Row index of ``_pad_proj_output_simple``: end-pad each head (-1 = zero)."""
    index = torch.full((n_heads * padded_head_dim,), -1, dtype=torch.long)
    for h in range(n_heads):
        d = h * padded_head_dim
        index[d : d + orig_head_dim] = torch.arange(
            h * orig_head_dim, (h + 1) * orig_head_dim
        )
    return index


def _rope_pad_index(n_heads, orig_head_dim, padded_head_dim):
    """Row index of ``pad_qk_proj_for_rope``: pad each rotary half (-1 = zero)."""
    orig_half = orig_head_dim // 2
    padded_half = padded_head_dim // 2
    index = torch.full((n_heads * padded_head_dim,), -1, dtype=torch.long)
    for h in range(n_heads):
        s = h * orig_head_dim
        d = h * padded_head_dim
        index[d : d + orig_half] = torch.arange(s, s + orig_half)
        index[d + padded_half : d + padded_half + orig_half] = torch.arange(
            s + orig_half, s + orig_head_dim
        )
    return index


def _pad_proj_output_simple(proj, n_heads, orig_head_dim, padded_head_dim):
    """End-pad each head of a [n_heads*head_dim, hidden] output projection.

    Used for V (no RoPE) and for Q/K/V on non-RoPE encoders. FP8 layers are
    padded exactly (``SpyreFP8Linear.select_rows``).
    """
    if _is_fp8_linear(proj):
        return proj.select_rows(
            _head_pad_index(n_heads, orig_head_dim, padded_head_dim)
        )
    w = proj.weight
    hidden = w.shape[1]
    new_w = torch.zeros(n_heads * padded_head_dim, hidden, dtype=w.dtype)
    for h in range(n_heads):
        s = h * orig_head_dim
        d = h * padded_head_dim
        new_w[d : d + orig_head_dim, :] = w[s : s + orig_head_dim, :]
    new_proj = nn.Linear(hidden, n_heads * padded_head_dim, bias=proj.bias is not None)
    new_proj.weight = nn.Parameter(new_w, requires_grad=False)
    if proj.bias is not None:
        new_b = torch.zeros(n_heads * padded_head_dim, dtype=proj.bias.dtype)
        for h in range(n_heads):
            s = h * orig_head_dim
            d = h * padded_head_dim
            new_b[d : d + orig_head_dim] = proj.bias[s : s + orig_head_dim]
        new_proj.bias = nn.Parameter(new_b, requires_grad=False)
    return new_proj


def _pad_proj_input_simple(proj, n_heads, orig_head_dim, padded_head_dim):
    """End-pad each head along the input dim of an O-style projection.

    Shape goes from [hidden, n_heads*orig_head_dim] to
    [hidden, n_heads*padded_head_dim]. Bias is along the output dim and is
    unchanged. FP8 layers are padded exactly (``SpyreFP8Linear.select_cols``).
    """
    if _is_fp8_linear(proj):
        return proj.select_cols(
            _head_pad_index(n_heads, orig_head_dim, padded_head_dim)
        )
    w = proj.weight
    hidden = w.shape[0]
    new_w = torch.zeros(hidden, n_heads * padded_head_dim, dtype=w.dtype)
    for h in range(n_heads):
        s = h * orig_head_dim
        d = h * padded_head_dim
        new_w[:, d : d + orig_head_dim] = w[:, s : s + orig_head_dim]
    new_proj = nn.Linear(n_heads * padded_head_dim, hidden, bias=proj.bias is not None)
    new_proj.weight = nn.Parameter(new_w, requires_grad=False)
    if proj.bias is not None:
        new_proj.bias = nn.Parameter(proj.bias.clone(), requires_grad=False)
    return new_proj


# ---------------------------------------------------------------------------
# Partial-RoPE alignment for split Q/K projections
#
# Shared by adapters whose model rotates only the first ``rope_dim`` dims of
# each head (partial RoPE) and/or needs the head padded to a Spyre stick.
# HF's ``rotate_half`` pairs (j, j + rope_dim//2) within the first ``rope_dim``
# dims; ``apply_rope_matmul`` pairs (j, j + head_dim//2) across the full head.
# These helpers reorder/pad the split projection weights (and biases, when
# present) so the two pairings agree. Used by hf_phi3 (bias-free) and
# hf_gpt_neox (bias-carrying); the bias branches no-op when ``proj.bias`` is None.
# ---------------------------------------------------------------------------


def rope_dim_permutation(head_dim, rope_dim):
    """Build index permutation aligning partial-RoPE pairing with apply_rope_matmul.

    HF rotate_half pairs (j, j+rope_dim//2) within the first rope_dim dims.
    apply_rope_matmul pairs (j, j+head_dim//2) across full head_dim.
    This reorders head_dim so both pairings agree.
    """
    rope_half = rope_dim // 2
    pass_half = (head_dim - rope_dim) // 2
    return torch.cat(
        [
            torch.arange(0, rope_half),
            torch.arange(rope_dim, rope_dim + pass_half),
            torch.arange(rope_half, rope_dim),
            torch.arange(rope_dim + pass_half, head_dim),
        ]
    )


def permute_proj_for_rope(proj, num_heads, head_dim, perm):
    """Permute a split Q/K projection's output dims within each head for RoPE.

    Permutes the weight, and the bias when present (e.g. GPT-NeoX carries an
    ``attention_bias`` on QKV; the bias must follow the same output-dim
    reordering as the weight or the rotary dims pick up the wrong offsets).
    Bias-free projections (Phi-3) skip the bias branch.
    """
    if _is_fp8_linear(proj):
        # Exact: FP8 rows (and their scales) move together, in place so the
        # module object (and any TP hooks on it) is kept.
        perm = torch.as_tensor(perm, dtype=torch.long)
        index = (
            torch.arange(num_heads).unsqueeze(1) * head_dim + perm.unsqueeze(0)
        ).reshape(-1)
        weight_device = proj.qweight.device
        proj.to("cpu")
        proj.assign_from(proj.select_rows(index))
        proj.to(weight_device)
        return
    # TP may load the shard directly on Spyre, whose eager backend cannot perform the advanced indexing used by this one-time permutation.
    weight_device = proj.weight.device
    weight_dtype = proj.weight.dtype
    w = proj.weight.data.to("cpu").view(num_heads, head_dim, -1)
    permuted_weight = w[:, perm, :].contiguous().view(num_heads * head_dim, -1)
    if weight_device.type == "spyre":
        from hf_adapters.spyre_tensor_parallel import _copy_linear

        permuted_weight = _copy_linear(
            permuted_weight,
            dtype=weight_dtype,
            device=weight_device,
        )
    else:
        permuted_weight = permuted_weight.to(weight_device)
    proj.weight = nn.Parameter(permuted_weight, requires_grad=False)
    if proj.bias is not None:
        bias_device = proj.bias.device
        b = proj.bias.data.to("cpu").view(num_heads, head_dim)
        proj.bias.data = (
            b[:, perm].contiguous().view(num_heads * head_dim).to(bias_device)
        )


def pad_qk_proj_for_rope(proj, n_heads, orig_head_dim, padded_head_dim):
    """Interleave-pad a split Q/K projection from orig_head_dim to padded_head_dim.

    Each head's data is placed so that ``apply_rope_matmul``'s
    ``[2, padded_head_dim//2]`` reshape sees the first rotary half in
    ``[0:orig_half]`` and the second in ``[padded_half:padded_half+orig_half]``;
    the gaps are zero and RoPE's identity-padding leaves them untouched. Zero
    dims contribute nothing to Q·K^T, so the result is numerically identical to
    the unpadded head. The bias (when present) is padded the same way. FP8
    layers are padded exactly (``SpyreFP8Linear.select_rows``).
    """
    if _is_fp8_linear(proj):
        return proj.select_rows(
            _rope_pad_index(n_heads, orig_head_dim, padded_head_dim)
        )
    orig_half = orig_head_dim // 2
    padded_half = padded_head_dim // 2
    w = proj.weight.data
    has_bias = proj.bias is not None
    hidden = w.shape[1]
    new_w = torch.zeros(n_heads * padded_head_dim, hidden, dtype=w.dtype)
    for h in range(n_heads):
        s = h * orig_head_dim
        d = h * padded_head_dim
        new_w[d : d + orig_half, :] = w[s : s + orig_half, :]
        new_w[d + padded_half : d + padded_half + orig_half, :] = w[
            s + orig_half : s + orig_head_dim, :
        ]
    new_proj = nn.Linear(hidden, n_heads * padded_head_dim, bias=has_bias)
    new_proj.weight = nn.Parameter(new_w, requires_grad=False)
    if has_bias:
        b = proj.bias.data
        new_b = torch.zeros(n_heads * padded_head_dim, dtype=b.dtype)
        for h in range(n_heads):
            s = h * orig_head_dim
            d = h * padded_head_dim
            new_b[d : d + orig_half] = b[s : s + orig_half]
            new_b[d + padded_half : d + padded_half + orig_half] = b[
                s + orig_half : s + orig_head_dim
            ]
        new_proj.bias = nn.Parameter(new_b, requires_grad=False)
    return new_proj


def pad_attention_heads(
    model, layers, orig_head_dim, padded_head_dim, num_heads, num_kv_heads
):
    """Zero-pad Q/K/V/O attention projections to a larger head_dim.

    Q and K use interleaved padding compatible with the RoPE [2, D/2]
    reshape: each half-group is padded separately so that
    ``apply_rope_matmul`` sees the original data in the correct
    positions and identity-rotates the zero-padded positions.

    V and O use simple end-padding per head (they don't pass through
    RoPE, so layout within a head doesn't matter).

    Head counts come from the local projections after TP sharding. Projection
    modules are preserved so their TP hooks (especially O's all-reduce) survive
    padding. Padded weights stay on CPU until the final model-to-Spyre move.

    Note: only Q/K *need* padding for RoPE stick alignment.  V and O
    could use the original head_dim (PyTorch SDPA supports E != Ev),
    which would shrink the KV cache. This is blocked by the Spyre
    compiler — see https://github.com/torch-spyre/torch-spyre/issues/1739.
    Once that is resolved, remove V/O padding here and rely on the
    ``v_head_dim`` infrastructure already wired through the block
    forwards and cache creation.

    Args:
        model: HF model — stores padded dim as ``model._spyre_head_dim``.
        layers: Iterable of decoder layers (each must have ``self_attn``).
        orig_head_dim: Original head dimension.
        padded_head_dim: Target head dimension (must be > orig_head_dim).
        num_heads: Config query-head count, used only as a fallback.
        num_kv_heads: Config KV-head count, used only as a fallback.
    """
    assert orig_head_dim % 2 == 0, f"head_dim must be even, got {orig_head_dim}"
    assert (
        padded_head_dim % 2 == 0
    ), f"padded head_dim must be even, got {padded_head_dim}"
    assert padded_head_dim > orig_head_dim, (
        f"padded_head_dim ({padded_head_dim}) must exceed "
        f"orig_head_dim ({orig_head_dim})"
    )
    assert padded_head_dim // 2 >= BLOCK_SIZE, (
        f"padded head_dim/2 ({padded_head_dim // 2}) must be >= "
        f"BLOCK_SIZE ({BLOCK_SIZE})"
    )

    def _pad_in_place(proj, pad_fn, n_heads):
        if _is_fp8_linear(proj):
            # FP8 layer: pad exactly (FP8 bytes + scales) and keep the module
            # object so hooks on it survive, as for dense layers below.
            proj.to("cpu")
            proj.assign_from(pad_fn(proj, n_heads, orig_head_dim, padded_head_dim))
            return
        # HF's TP loader may already have placed this shard on Spyre. Copy it
        # once before slicing; the final model move supplies the Linear layout.
        proj.to("cpu")
        padded = pad_fn(proj, n_heads, orig_head_dim, padded_head_dim)
        proj.weight = padded.weight
        proj.bias = padded.bias
        proj.in_features = padded.in_features
        proj.out_features = padded.out_features
        if hasattr(proj, "_spyre_global_out_features"):
            proj._spyre_global_out_features = (
                proj._spyre_global_out_features // orig_head_dim * padded_head_dim
            )

    for layer in layers:
        attn = layer.self_attn
        local_q_heads = _projection_head_count(
            attn.q_proj, num_heads, orig_head_dim, weight_shard=True
        )
        local_k_heads = _projection_head_count(
            attn.k_proj, num_kv_heads, orig_head_dim, weight_shard=True
        )
        local_v_heads = _projection_head_count(
            attn.v_proj, num_kv_heads, orig_head_dim, weight_shard=True
        )
        _pad_in_place(attn.q_proj, pad_qk_proj_for_rope, local_q_heads)
        _pad_in_place(attn.k_proj, pad_qk_proj_for_rope, local_k_heads)
        # V/O padding: needed until torch-spyre/torch-spyre#1739 is resolved.
        _pad_in_place(attn.v_proj, _pad_proj_output_simple, local_v_heads)
        _pad_in_place(attn.o_proj, _pad_proj_input_simple, local_q_heads)
        attn.head_dim = padded_head_dim

    model._spyre_head_dim = padded_head_dim


def pad_attention_heads_linear(
    model, attentions, orig_head_dim, padded_head_dim, num_heads
):
    """Zero-pad standard ``q_proj``/``k_proj``/``v_proj``/``out_proj`` heads.

    This is the non-RoPE MHA layout used by OPT, GPT-Neo, and SigLIP. All four
    projections use per-head end-padding. The original attention scale remains
    valid because the added Q/K dimensions are zero.
    """
    assert padded_head_dim > orig_head_dim, (
        f"padded_head_dim ({padded_head_dim}) must exceed "
        f"orig_head_dim ({orig_head_dim})"
    )
    assert (
        padded_head_dim >= BLOCK_SIZE
    ), f"padded_head_dim ({padded_head_dim}) must be >= BLOCK_SIZE ({BLOCK_SIZE})"

    for attn in attentions:
        attn.q_proj = _pad_proj_output_simple(
            attn.q_proj, num_heads, orig_head_dim, padded_head_dim
        )
        attn.k_proj = _pad_proj_output_simple(
            attn.k_proj, num_heads, orig_head_dim, padded_head_dim
        )
        attn.v_proj = _pad_proj_output_simple(
            attn.v_proj, num_heads, orig_head_dim, padded_head_dim
        )
        attn.out_proj = _pad_proj_input_simple(
            attn.out_proj, num_heads, orig_head_dim, padded_head_dim
        )
        if hasattr(attn, "head_dim"):
            attn.head_dim = padded_head_dim

    model._spyre_head_dim = padded_head_dim


def pad_encoder_mlp(layers, orig_inter, padded_inter):
    """Zero-pad each encoder layer's MLP intermediate dim to a stick boundary.

    Pads ``layer.mlp.fc1`` output and ``layer.mlp.fc2`` input so the
    contraction (K) dim of the fc2 matmul is stick-aligned on Spyre.
    """
    for layer in layers:
        mlp = layer.mlp
        mlp.fc1 = _pad_proj_output_simple(mlp.fc1, 1, orig_inter, padded_inter)
        mlp.fc2 = _pad_proj_input_simple(mlp.fc2, 1, orig_inter, padded_inter)


def pad_attention_heads_simple(
    model, layers, orig_head_dim, padded_head_dim, num_heads
):
    """Zero-pad Q/K/V/O attention projections for non-RoPE encoders (BERT).

    Counterpart of ``pad_attention_heads`` for encoders that do not run RoPE.
    All four projections use simple end-padding per head (no interleaved
    ``[2, D/2]`` layout). Used to lift ``head_dim`` to a Spyre stick boundary
    (one stick = ``BLOCK_SIZE`` elements at fp16) so SDPA / Q-K matmul lower
    cleanly — e.g. all-MiniLM-L6-v2 (head_dim=32 → 64).

    Updates ``BertSelfAttention`` attributes that the compiled block closes
    over: ``attention_head_size`` and ``all_head_size``. ``num_attention_heads``
    stays. The SDPA scale is auto-computed from the tensor's last dim, so no
    explicit scale fixup is needed.

    Args:
        model: HF model — stores padded dim as ``model._spyre_head_dim``.
        layers: Iterable of encoder layers (each must have ``attention.self``
            and ``attention.output.dense``).
        orig_head_dim: Original head dimension.
        padded_head_dim: Target head dimension (must be > orig_head_dim and
            >= BLOCK_SIZE).
        num_heads: Number of attention heads.
    """
    assert padded_head_dim > orig_head_dim, (
        f"padded_head_dim ({padded_head_dim}) must exceed "
        f"orig_head_dim ({orig_head_dim})"
    )
    assert (
        padded_head_dim >= BLOCK_SIZE
    ), f"padded_head_dim ({padded_head_dim}) must be >= BLOCK_SIZE ({BLOCK_SIZE})"

    for layer in layers:
        attn = layer.attention.self
        attn.query = _pad_proj_output_simple(
            attn.query, num_heads, orig_head_dim, padded_head_dim
        )
        attn.key = _pad_proj_output_simple(
            attn.key, num_heads, orig_head_dim, padded_head_dim
        )
        attn.value = _pad_proj_output_simple(
            attn.value, num_heads, orig_head_dim, padded_head_dim
        )
        layer.attention.output.dense = _pad_proj_input_simple(
            layer.attention.output.dense,
            num_heads,
            orig_head_dim,
            padded_head_dim,
        )
        attn.attention_head_size = padded_head_dim
        attn.all_head_size = num_heads * padded_head_dim
        # SDPA's default scale is 1/sqrt(D) on the *padded* dim, but Q·K^T
        # only sums over the original non-zero entries. Stash the original
        # so the compiled block can pass scale=1/sqrt(orig) explicitly.
        attn._spyre_orig_head_dim = orig_head_dim

    model._spyre_head_dim = padded_head_dim


def patch_layernorm(*layernorms):
    """Patch ``nn.LayerNorm`` *instances* to a manual decomposition on Spyre.

    The fused ``F.layer_norm`` lowering can produce **NaN** on Spyre for some
    models (small-variance / near-constant rows).
    The Spyre path recomputes LayerNorm as explicit ops with the mean/variance
    reduction in **fp32** (matching CPU's hidden fp32 accumulate), normalizing
    back in the input dtype. CPU keeps stock ``F.layer_norm``.

    Patches the given **instances** (binds a new ``forward``), not the
    ``nn.LayerNorm`` class, so it never perturbs LayerNorms in other adapters.

    Args:
        *layernorms: ``nn.LayerNorm`` instances to patch (skips ``None``).
    """

    def _forward(self, x):
        if x.device.type == "spyre":
            # Reduction in fp32 (matches CPU's hidden fp32 accumulate); the
            # normalize + affine run back in the input dtype.
            xf = x.float()
            mean = xf.mean(-1, keepdim=True)
            d = xf - mean
            variance = (d * d).mean(-1, keepdim=True)
            inv = torch.rsqrt(variance + self.eps).to(x.dtype)
            h = (x - mean.to(x.dtype)) * inv
            if self.weight is not None:
                h = h * self.weight
            if self.bias is not None:
                h = h + self.bias
            return h
        return torch.nn.functional.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, self.eps
        )

    for ln in layernorms:
        if ln is None:
            continue
        assert isinstance(
            ln, torch.nn.LayerNorm
        ), f"patch_layernorm expects nn.LayerNorm instances, got {type(ln)}"
        bind_method(ln, "forward", _forward)


def _largest_prime_factor(n: int) -> int:
    """Largest prime factor, or 1 for a single stick, for the LM-head span."""
    return int(max(factorint(n), default=1))


# Spyre per-core EAR (effective address range) limit for one tensor: 256 MB.
_EAR_LIMIT_BYTES = 256 * 1024 * 1024


def _get_lm_head(model):
    """Return the model's output-projection (LM head) module, or ``None``."""
    for name in ("lm_head", "embed_out"):
        head = getattr(model, name, None)
        if head is not None and hasattr(head, "weight"):
            return head
    return None


def pad_lm_head(model, *, min_vocab_size: int | None = None):
    """Pad the LM head vocab dim up to a stick boundary with a "smooth" stick count.

    The lm_head is a ``batchmatmul`` ``X[M,K] @ W[K,N]`` (K=hidden, N=padded_vocab)
    whose weight sticks on N: physical dims ``[N/BLOCK_SIZE sticks, K, BLOCK_SIZE]``.
    Work division splits the stick axis (``N/BLOCK_SIZE``) across cores. When that
    count has a large prime factor, the per-core residual can't be made small
    enough and its span overflows the 256 MB per-core EAR limit, aborting the
    bundler (``dxp_standalone --bundle`` SIGABRT in
    ``sdsc_fused_bmm_transpose_unsqueeze``).

    So we add sticks until the count is "smooth" enough that the worst-case
    residual fits: ``largest_prime_factor(sticks) * hidden * BLOCK_SIZE *
    dtype_bytes <= EAR_LIMIT``. The bound uses the largest prime factor as the
    smallest extent the splitter can be forced to leave on one core, and the full
    K (a core reuses the whole K of its N-partition under weight-stationary
    reuse). This is conservative — the exact split rule is inferred from the error,
    not read from compiler source — but it reproduces the observed spans and never
    under-pads. Examples: 152064 -> 2376 = 2**3*3**3*11 fits as-is; 151936 -> 2374
    = 2*1187 would leave residual 1187 (297 MB at hidden 2048), so bump to
    2375 = 5**3*19; primes (2377, 1601) are the worst case.

    Smooth counts are dense, so bumps are tiny (0-1 sticks for every current
    model). Keeps the single-kernel lm_head — no per-token decode cost, unlike
    ``chunk_lm_head`` (the fallback when even a smooth count can't fit).

    ``min_vocab_size`` can request a common local width for uneven TP shards;
    the result is still rounded up to a suitable stick count. No-op when
    ``model`` has no ``lm_head`` (e.g. backbones loaded via ``AutoModel`` for
    embedding workloads).
    """
    head = _get_lm_head(model)
    if head is None:
        return
    w = head.weight
    vocab = w.shape[0]
    padded = padded_vocab_size(
        max(vocab, min_vocab_size or vocab), w.shape[1], w.element_size()
    )
    if padded != vocab:
        head.weight = nn.Parameter(
            F.pad(w, (0, 0, 0, padded - vocab)), requires_grad=False
        )


def padded_vocab_size(vocab: int, hidden: int, dtype_bytes: int) -> int:
    """Smallest stick-aligned output width >= ``vocab`` that fits the EAR limit.

    The padding rule of :func:`pad_lm_head`, for any ``[vocab, hidden]``
    output-projection weight that is not the model's ``lm_head``.
    """
    # Max residual sticks whose per-core span fits the EAR limit.
    max_residual = _EAR_LIMIT_BYTES // (hidden * BLOCK_SIZE * dtype_bytes)
    sticks = (vocab + BLOCK_SIZE - 1) // BLOCK_SIZE
    while _largest_prime_factor(sticks) > max_residual:
        sticks += 1
    return sticks * BLOCK_SIZE


def prepare_lm_head_for_spyre(
    model,
    *,
    logits_processor: Callable[[torch.Tensor], torch.Tensor] | None = None,
):
    """Pad and compile an LM head, including tied-vocabulary TP gathering.

    Hugging Face shards a tied output projection together with its rowwise
    token embedding. Adapters bypass the stock Transformers causal-LM forward,
    so they must reconstruct those rank-local vocabulary logits themselves.
    Keep that policy here rather than teaching each model adapter about TP.

    TP sharding is inferred only for a head that was tied to the input
    embedding before :func:`untie_embedding_and_lm_head` cloned it. Merely
    finding a device mesh on a replicated embedding is not sufficient. The
    local projection, compiled all-gather, removal of per-rank padding, and any
    model-specific logit transform are captured in one graph.

    ``logits_processor`` runs after a possible gather. It can crop the padded
    vocabulary or apply architecture-specific scaling/softcapping.
    """
    head = _get_lm_head(model)
    if head is None:
        model._spyre_lm_head_forward = None
        model._spyre_lm_head_tp_mesh = None
        return

    embedding = (
        model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    )
    was_tied = getattr(model, "_spyre_lm_head_was_tied", None)
    if was_tied is None:
        was_tied = (
            embedding is not None
            and embedding.weight.data_ptr() == head.weight.data_ptr()
        )

    unpadded_local_vocab = head.weight.shape[0]
    mesh = getattr(embedding, "_hf_device_mesh", None) if was_tied else None
    shard_sizes: tuple[int, ...] | None = None
    if mesh is not None and mesh.size() > 1:
        from torch.distributed.tensor.placement_types import Shard

        global_vocab = text_config(model.config).vocab_size
        rank = mesh.get_local_rank()
        expected_local_vocab, _ = Shard.local_shard_size_and_offset(
            global_vocab, mesh.size(), rank
        )
        if unpadded_local_vocab == expected_local_vocab:
            shard_sizes = tuple(
                int(
                    Shard.local_shard_size_and_offset(
                        global_vocab, mesh.size(), shard_rank
                    )[0]
                )
                for shard_rank in range(mesh.size())
            )
        else:
            assert unpadded_local_vocab == global_vocab, (
                "tied LM head has an unexpected vocabulary shape: "
                f"local={unpadded_local_vocab}, global={global_vocab}, "
                f"expected_shard={expected_local_vocab}"
            )

    # all_gather requires equal input shapes, even when the global vocabulary
    # is not evenly divisible by the TP degree.
    pad_lm_head(
        model,
        min_vocab_size=max(shard_sizes) if shard_sizes is not None else None,
    )
    model._spyre_lm_head_tp_mesh = mesh if shard_sizes is not None else None

    gathered_shard_sizes: tuple[int, ...] | None = None
    if shard_sizes is not None:
        assert mesh is not None
        padded_local_vocab = head.weight.shape[0]
        if any(size != padded_local_vocab for size in shard_sizes):
            gathered_shard_sizes = shard_sizes
        group_size = mesh.size()
        group_name = mesh.get_group().group_name

    if shard_sizes is not None:
        from hf_adapters.spyre_tensor_parallel import (
            spyre_compiled_all_gather_last_dim,
        )

        def lm_head_forward(hidden_states):
            logits = head(hidden_states)
            logits = spyre_compiled_all_gather_last_dim(
                logits,
                group_size,
                group_name,
                shard_sizes=gathered_shard_sizes,
            )
            if logits_processor is not None:
                logits = logits_processor(logits)
            return logits

    else:

        def lm_head_forward(hidden_states):
            logits = head(hidden_states)
            if logits_processor is not None:
                logits = logits_processor(logits)
            return logits

    model._spyre_lm_head_forward = torch.compile(
        lm_head_forward, dynamic=False, fullgraph=True
    )


def run_lm_head(model, hidden_states, *, logits_to_keep: int = 0):
    """Run the prepared head on the last requested rows (0 keeps every row)."""
    lm_head_forward = getattr(model, "_spyre_lm_head_forward", None)
    if lm_head_forward is None:
        raise RuntimeError("the model has not had an LM head prepared for Spyre")
    if logits_to_keep:
        hidden_states = hidden_states[:, -logits_to_keep:, :].contiguous()
    return lm_head_forward(hidden_states)


def chunk_lm_head(model, num_chunks=8):
    """Split the LM head weight into N stick-padded chunks along the vocab dim.

    Fallback for when a single ``pad_lm_head`` head can't fit the 256 MB per-core
    EAR limit — i.e. no ``num_chunks``-free smooth stick count brings
    ``largest_prime_factor(sticks) * hidden * BLOCK_SIZE * dtype_bytes`` under the
    limit (only reachable at very large hidden). Splitting into N independent
    ``nn.Linear`` heads cuts each chunk's vocab extent by ~N, shrinking the
    per-core span at the cost of N kernels + N D2H copies + a CPU cat per token.

    Currently **unused**: every supported model (incl. 200K–262K vocab Phi-4 /
    Gemma) fits a single smooth-padded head, which is cheaper. Kept as the escape
    hatch for future models that don't. Callers must run the chunks and cat on
    CPU themselves (see ``model._spyre_lm_head_chunks`` /
    ``model._spyre_lm_chunk_sizes``).

    No-op when ``model`` has no ``lm_head``.
    """
    if not hasattr(model, "lm_head"):
        return
    w = model.lm_head.weight  # [vocab, hidden]
    vocab, hidden = w.shape
    chunk_size = (vocab + num_chunks - 1) // num_chunks

    STICK = 64
    chunks = nn.ModuleList()
    real_sizes = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, vocab)
        w_chunk = w[start:end].clone()
        sz = w_chunk.shape[0]
        real_sizes.append(sz)
        padded_sz = ((sz + STICK - 1) // STICK) * STICK
        if padded_sz != sz:
            w_chunk = F.pad(w_chunk, (0, 0, 0, padded_sz - sz))
        chunk = nn.Linear(hidden, padded_sz, bias=False)
        chunk.weight = nn.Parameter(w_chunk, requires_grad=False)
        chunks.append(chunk)

    model._spyre_lm_head_chunks = chunks
    model._spyre_lm_chunk_sizes = real_sizes


def split_fused_linear(w: torch.Tensor) -> tuple[nn.Linear, nn.Linear]:
    """Split a [2*out, in] fused weight into two [out, in] nn.Linear modules.

    Used by models with fused QKV (phi3) or fused gate+up MLP (granitemoehybrid).
    Each half of the weight becomes a separate linear layer with bias=False.

    If the weight is already on Spyre, its device layout may have the stick
    dimension on dim 0. Cloning an offset slice of such a tensor (w[half:])
    fails in torch_spyre's restickify pass ("no mechanism to resolve stick
    incompatibility"). To avoid that, split on CPU and upload each half so
    Spyre assigns a fresh layout.
    """
    half = w.shape[0] // 2
    hidden = w.shape[1]
    device = w.device

    src = w.detach()
    if device.type != "cpu":
        src = src.to("cpu")

    def _mk(data):
        p = nn.Linear(hidden, half, bias=False)
        p.weight = nn.Parameter(data.clone().to(device), requires_grad=False)
        return p

    return _mk(src[:half]), _mk(src[half:])


# ---------------------------------------------------------------------------
# Mask builders
# ---------------------------------------------------------------------------


def _mask_fill_value(dtype):
    """Finite fill for masked attention positions (NOT ``-inf``).

    Spyre stores fp16 and bf16 as SEN169_FP16, so use the fp16 range for both.
    ``finfo(fp16).min / 2`` underflows ``exp()`` to zero and stays in range.
    """
    storage_dtype = torch.float16 if dtype in (torch.float16, torch.bfloat16) else dtype
    return torch.finfo(storage_dtype).min / 2


def query_validity_mask(attention_mask):
    """Return ``[B, Lq]`` validity from a zero/negative additive attention mask.

    A real query in the adapters' causal masks can attend to its own cache
    slot. Left-padding queries have no zero entry anywhere in their row. This
    also handles masks with more than one head, without extracting a diagonal
    or reading cache positions back to the host.
    """
    if attention_mask.device.type == "spyre" and not torch.compiler.is_compiling():
        return _compiled_query_validity_mask(attention_mask)
    return (attention_mask == 0).any(dim=-1).any(dim=1).to(attention_mask.dtype)


_compiled_query_validity_mask = torch.compile(
    query_validity_mask, dynamic=False, fullgraph=True
)


def build_prefill_mask(
    batch_size,
    padded_len,
    max_cache_len,
    prompt_offsets,
    dtype=torch.float16,
    *,
    query_start=0,
):
    """Causal prefill mask for a query window in the full KV-cache coordinates.

    ``padded_len`` is the number of query rows in this invocation and
    ``query_start`` is their first cache position.  The latter is zero for a
    one-shot prefill and advances by the chunk size for chunked prefill.
    """
    fill = _mask_fill_value(dtype)
    mask = torch.zeros((batch_size, 1, padded_len, max_cache_len), dtype=dtype)
    # Left-padding columns are the same regardless of query_start.
    if isinstance(prompt_offsets, torch.Tensor):
        for b in range(batch_size):
            mask[b, :, :, : prompt_offsets[b].item()] = fill
    else:
        mask[:, :, :, :prompt_offsets] = fill
    query_positions = query_start + torch.arange(padded_len)
    future = torch.arange(max_cache_len).unsqueeze(0) > query_positions.unsqueeze(1)
    mask.masked_fill_(future, fill)
    return mask


class _ChunkedPrefillMaskBuilder:
    """Build successive chunk masks without copying every full mask from CPU.

    A chunk beginning at ``s + chunk_size`` has the same causal frontier as the
    chunk beginning at ``s``, shifted right by ``chunk_size`` columns. Keeping
    that causal mask resident on the device therefore reduces every later mask
    to a fixed-shape ``cat`` followed by ``minimum`` with the (small, broadcast)
    left-padding mask. Only the first full ``[B, 1, Lq, Lk]`` causal mask
    crosses the host/device boundary.

    Gemma's causal sliding-window mask follows the same recurrence, with the
    columns shifted in on the left encoding the moving lower window boundary.
    Sliding states are initialized lazily because most adapters only need the
    plain causal mask.
    """

    def __init__(
        self,
        batch_size,
        chunk_size,
        max_cache_len,
        prompt_offsets,
        dtype=torch.float16,
        *,
        device=DEVICE,
    ):
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.max_cache_len = max_cache_len
        self.dtype = dtype
        self.device = device
        self._query_start = 0
        self._sliding_states = {}
        offsets = (
            prompt_offsets.detach().to("cpu").tolist()
            if isinstance(prompt_offsets, torch.Tensor)
            else [prompt_offsets] * batch_size
        )
        # Match the prefix slices used by build_prefill_mask, including their
        # clipping at the cache boundary. Retain only O(batch) CPU metadata.
        self._padding_end = torch.tensor(
            [slice(None, int(offset)).indices(max_cache_len)[1] for offset in offsets],
            dtype=torch.long,
        )

        # Keep the real batch dimension. Spyre's elementwise lowering does not
        # reliably materialize a batch-broadcast input here.
        self._causal = build_prefill_mask(
            batch_size, chunk_size, max_cache_len, 0, dtype=dtype
        ).to(device)
        # Single-chunk prefill never advances. Avoid allocating, converting and
        # transferring the potentially large advance-only buffer in that case.
        self._zero_chunk = None
        self._masked_chunk = None

        padding_mask = torch.zeros((batch_size, 1, 1, max_cache_len), dtype=dtype)
        fill = _mask_fill_value(dtype)
        for batch_idx in range(batch_size):
            padding_mask[batch_idx, :, :, : self._padding_end[batch_idx].item()] = fill
        self._padding_mask = padding_mask.to(device)

    def _advance(self, state, shifted_in):
        return torch.cat((shifted_in, state[..., : -self.chunk_size]), dim=-1)

    def build(self, query_start):
        """Return the causal mask for the next sequential query chunk."""
        if query_start != self._query_start:
            raise ValueError(
                "chunked prefill masks must be requested sequentially: "
                f"expected query_start={self._query_start}, got {query_start}"
            )
        if query_start:
            if self._zero_chunk is None:
                self._zero_chunk = torch.zeros(
                    (self.batch_size, 1, self.chunk_size, self.chunk_size),
                    dtype=self.dtype,
                ).to(self.device)
            self._causal = self._advance(self._causal, self._zero_chunk)
        mask = torch.minimum(self._causal, self._padding_mask)
        # Gemma's shared sliding-window helper sees this tensor before it enters
        # a compiled block. Keep the builder metadata on the Python Tensor
        # wrapper so it can use the device-resident sliding recurrence too.
        mask._spyre_chunked_prefill_builder = self
        mask._spyre_chunked_prefill_query_start = query_start
        self._query_start += self.chunk_size
        return mask

    def live_query_rows(self, query_start):
        """Return CPU row validity from the causal mask's padding boundary."""
        query = query_start + torch.arange(self.chunk_size)
        return (query[None, :] >= self._padding_end[:, None]) & (
            self._padding_end[:, None] < self.max_cache_len
        )

    def compact_sliding_mask(
        self, mask, query_start, query_cache_coords, sliding_window, key_cache_coords
    ):
        """Build only the ring-cache columns of a known chunked causal mask.

        The builder already knows every logical mask entry from the causal
        frontier and left-padding boundary. Reconstruct the compact input on
        CPU rather than transferring the full device mask back to gather it.
        """
        keys = key_cache_coords.detach().to("cpu", dtype=torch.long)
        if keys.ndim != 1:
            raise ValueError(
                f"key_cache_coords must be one-dimensional, got {tuple(keys.shape)}"
            )
        keys = keys[None, None, :]
        query = query_start + torch.arange(self.chunk_size)
        allowed = (keys >= self._padding_end[:, None, None]) & (
            keys <= query[None, :, None]
        )
        compact = torch.full(
            allowed.shape, _mask_fill_value(mask.dtype), dtype=mask.dtype
        ).masked_fill(allowed, 0)
        # Keep the ordinary helper's distinction between finite base-mask
        # padding and -inf outside the sliding band or in unwritten slots.
        band_query = query_cache_coords.detach().to("cpu", dtype=torch.long)
        delta = band_query[:, :, None] - keys
        invalid = (keys < 0) | (keys >= self.max_cache_len)
        out_of_band = (delta < 0) | (delta >= sliding_window) | invalid
        return compact.masked_fill(out_of_band, -torch.inf)[:, None, :, :].to(
            mask.device
        )

    def _build_sliding_state(self, query_start, sliding_window):
        if query_start == 0 and sliding_window >= self.chunk_size:
            return self._causal

        state = build_prefill_mask(
            self.batch_size,
            self.chunk_size,
            self.max_cache_len,
            0,
            dtype=self.dtype,
            query_start=query_start,
        )
        fill = _mask_fill_value(self.dtype)
        for row in range(self.chunk_size):
            lower_bound = max(0, query_start + row - sliding_window + 1)
            state[..., row, :lower_bound] = fill
        return state.to(self.device)

    def _sliding_shifted_in(self, query_start, sliding_window):
        """Columns inserted while advancing a clipped sliding window."""
        first_lower_bound = max(0, query_start - sliding_window + 1)
        last_lower_bound = max(0, query_start + self.chunk_size - sliding_window)
        if last_lower_bound == 0:
            return self._zero_chunk
        if first_lower_bound >= self.chunk_size:
            if self._masked_chunk is None:
                self._masked_chunk = torch.full(
                    (
                        self.batch_size,
                        1,
                        self.chunk_size,
                        self.chunk_size,
                    ),
                    _mask_fill_value(self.dtype),
                    dtype=self.dtype,
                ).to(self.device)
            return self._masked_chunk

        # Exactly one advance can straddle either edge of the fixed-size
        # shifted-in chunk. Transfer that small [B,1,Lq,Lq] pattern once; all
        # other advances reuse the all-zero or all-masked resident tensors.
        shifted_in = torch.zeros(
            (self.batch_size, 1, self.chunk_size, self.chunk_size), dtype=self.dtype
        )
        fill = _mask_fill_value(self.dtype)
        for row in range(self.chunk_size):
            lower_bound = min(
                self.chunk_size,
                max(0, query_start + row - sliding_window + 1),
            )
            shifted_in[..., row, :lower_bound] = fill
        return shifted_in.to(self.device)

    def add_causal_sliding_window(self, mask, query_start, sliding_window):
        """Intersect ``mask`` with Gemma's causal sliding window on-device."""
        state_entry = self._sliding_states.get(sliding_window)
        if state_entry is None:
            sliding_state = self._build_sliding_state(query_start, sliding_window)
        else:
            state_start, sliding_state = state_entry
            if query_start == state_start + self.chunk_size:
                shifted_in = self._sliding_shifted_in(query_start, sliding_window)
                sliding_state = self._advance(sliding_state, shifted_in)
            elif query_start != state_start:
                # This is not expected from generate(), but keeps the helper
                # correct if an adapter asks for a discontinuous chunk.
                sliding_state = self._build_sliding_state(query_start, sliding_window)
        self._sliding_states[sliding_window] = (query_start, sliding_state)
        return torch.minimum(mask, sliding_state)


def build_expansion_mask(
    batch_size,
    block_size,
    max_cache_len,
    used_cache_len,
    prompt_offsets,
    dtype=torch.float16,
):
    """Causal mask for an expansion decode step."""
    fill = _mask_fill_value(dtype)
    mask = torch.zeros((batch_size, 1, block_size, max_cache_len), dtype=dtype)
    if isinstance(prompt_offsets, torch.Tensor):
        for b in range(batch_size):
            mask[b, :, :, : prompt_offsets[b].item()] = fill
    else:
        mask[:, :, :, :prompt_offsets] = fill
    for j in range(block_size):
        attend_up_to = used_cache_len - block_size + j + 1
        mask[:, :, j, attend_up_to:] = fill
    return mask


def build_decode_mask(
    batch_size,
    max_cache_len,
    cache_len,
    prompt_offsets,
    dtype=torch.float16,
):
    """Mask for a single-token decode step: ``[B, 1, 1, max_cache_len]``.

    The one query row is the token being written at cache column ``cache_len``, so
    it attends to every real column up to and including its own
    (``prompt_offsets[b] .. cache_len``) and nothing beyond (the cache tail is
    unwritten). With a single query row there is only one causal cutoff, so no
    per-row loop is needed.
    """
    fill = _mask_fill_value(dtype)
    mask = torch.zeros((batch_size, 1, 1, max_cache_len), dtype=dtype)
    if isinstance(prompt_offsets, torch.Tensor):
        for b in range(batch_size):
            mask[b, :, :, : prompt_offsets[b].item()] = fill
    else:
        mask[:, :, :, :prompt_offsets] = fill
    mask[:, :, :, cache_len + 1 :] = fill
    return mask


def _materialize_decode_mask_heads(mask, num_heads):
    """Expand ``[B,1,1,Lk]`` decode mask to ``[B,H,1,Lk]`` (contiguous)."""
    if mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[2] != 1:
        raise ValueError(
            "decode mask head materialization requires [B,1,1,Lk], got "
            f"{tuple(mask.shape)}"
        )
    return mask.expand(mask.shape[0], num_heads, 1, mask.shape[3]).contiguous()


def build_prefill_mask_right_padded(
    batch_size,
    padded_len,
    actual_lengths,
    is_causal=True,
    dtype=torch.float16,
):
    """Prefill mask for right-padded sequences.

    Used by the embedding path. Sequences are right-padded: real tokens
    occupy positions ``0..actual_lengths[b]-1`` and trailing positions
    ``actual_lengths[b]..padded_len-1`` hold padding. Cache length equals
    ``padded_len`` since there is no decode budget — embeddings are
    prefill-only.

    When ``is_causal=True`` (default), token ``i`` attends to ``0..i``.
    When ``is_causal=False``, real tokens attend to every real token —
    used by embedding models with ``config.is_causal=False``.

    Compared to ``build_prefill_mask`` (left-padded, used by ``generate``):
      - Padding columns to mask are at the **end** of the row, not the start.
      - Output shape is ``[B, 1, padded_len, padded_len]``; there is no
        separate ``max_cache_len`` because no decode follows.

    Padding-position rows compute garbage; callers crop them away when
    returning ``[B, actual_length, H]``.
    """
    mask = torch.zeros((batch_size, 1, padded_len, padded_len), dtype=dtype)
    if is_causal:
        for i in range(padded_len):
            mask[:, :, i, i + 1 :] = -torch.inf
    if isinstance(actual_lengths, torch.Tensor):
        for b in range(batch_size):
            mask[b, :, :, actual_lengths[b].item() :] = -torch.inf
    else:
        mask[:, :, :, actual_lengths:] = -torch.inf
    return mask


def add_sliding_window_band(mask, sliding_window):
    """Restrict an additive bidirectional mask to a local ``±sliding_window`` band.

    ModernBERT alternates global (full) attention layers with local
    (sliding-window) layers. The local layers let token ``i`` attend only to
    tokens ``j`` with ``|i - j| <= sliding_window`` — matching HF's
    ``create_bidirectional_sliding_window_mask`` (inclusive on both sides,
    using ``config.sliding_window`` directly).

    Takes the global additive mask ``[B, 1, L, L]`` (zeros for allowed pairs,
    ``-inf`` for padding) and returns a new mask with the same padding plus
    ``-inf`` on every off-band pair. The global padding is preserved by adding,
    so padded columns stay masked in the local layers too.

    Built on CPU (the band is a static ``[L, L]`` pattern) then left for the
    caller to move to ``DEVICE`` alongside the global mask.
    """
    padded_len = mask.shape[-1]
    idx = torch.arange(padded_len)
    off_band = (idx[:, None] - idx[None, :]).abs() > sliding_window  # [L, L]
    band = torch.zeros((padded_len, padded_len), dtype=mask.dtype)
    band[off_band] = -torch.inf
    return mask + band[None, None, :, :]


def add_causal_sliding_window_band(
    mask,
    query_cache_coords,
    sliding_window,
    *,
    key_cache_coords=None,
):
    """Restrict an additive *causal* mask to a backward ``sliding_window`` band.

    Gemma 4's sliding ("local") attention layers are causal AND windowed: a
    query may attend to a key only when ``0 <= query_pos - key_pos <
    sliding_window`` (HF's ``create_sliding_window_causal_mask`` uses an
    exclusive lower bound — a window of ``sliding_window`` keys ending at the
    query). The global ("full") layers use the plain causal mask unchanged.

    This works in the **KV-cache coordinate system** used by ``generate`` and
    the test harness, where cache column ``c`` holds the token whose absolute
    position is ``c - prompt_offset`` and a query row's cache coordinate ``r``
    has absolute position ``r - prompt_offset``. The ``prompt_offset`` cancels
    in the difference, so ``query_pos - key_pos == r - c`` — the band is an
    index distance between the query's cache coordinate and the key column.
    This is why the caller passes cache coordinates, not absolute positions.

    Unlike ``add_sliding_window_band`` (symmetric ±window, for bidirectional
    encoders), the band here is one-sided (causal).

    Args:
        mask: additive causal mask ``[B, 1, Lq, Lk]`` (0 allowed, -inf masked);
            ``Lk`` is the cache length.
        query_cache_coords: ``[B, Lq]`` cache coordinate of each query row
            (column index the row's token occupies / will occupy in the cache).
        sliding_window: window size (number of keys, exclusive lower bound).
        key_cache_coords: Optional ``[Lk_compact]`` mapping from each physical
            cache column to its logical full-cache coordinate. Negative entries
            name slots that have not been written yet. When present, the base
            mask is gathered into physical cache order before the band is
            applied; this is used by chunked prefill's compact ring buffer.

    Returns a new mask with the base padding/causality preserved plus a masked
    fill value on every key outside ``(q - sliding_window, q]``. Same
    device/dtype as ``mask``.

    Ordinary masks retain the CPU path because combining integer-comparison
    predicates with the fp16/bf16 base mask still encounters a staggered layout
    restriction (torch-spyre#2252). Chunked-prefill masks carry a private builder
    that advances a device-resident sliding state in logical cache order, or
    reconstructs only compact ring-cache columns from causal/padding metadata.
    These paths avoid a full mask round-trip per chunk. All paths avoid
    combining two masked cells on-device by addition; ``-inf + -inf`` has been
    observed to produce NaN on Spyre in bf16.
    """
    chunked_builder = getattr(mask, "_spyre_chunked_prefill_builder", None)
    if chunked_builder is not None and key_cache_coords is not None:
        return chunked_builder.compact_sliding_mask(
            mask,
            mask._spyre_chunked_prefill_query_start,
            query_cache_coords,
            sliding_window,
            key_cache_coords,
        )
    if chunked_builder is not None:
        return chunked_builder.add_causal_sliding_window(
            mask,
            mask._spyre_chunked_prefill_query_start,
            sliding_window,
        )

    mask_cpu = mask.to("cpu")
    if key_cache_coords is None:
        lk = mask.shape[-1]
        k_col = torch.arange(lk)[None, None, :]  # [1, 1, Lk] on CPU
        invalid = None
    else:
        key_cache_coords = key_cache_coords.detach().to("cpu", dtype=torch.long)
        if key_cache_coords.ndim != 1:
            raise ValueError(
                "key_cache_coords must be one-dimensional, got "
                f"{tuple(key_cache_coords.shape)}"
            )
        logical_lk = mask.shape[-1]
        valid = (key_cache_coords >= 0) & (key_cache_coords < logical_lk)
        compact_shape = (*mask.shape[:-1], key_cache_coords.numel())
        compact_mask = torch.zeros(compact_shape, dtype=mask.dtype)
        if valid.any():
            compact_mask[..., valid] = mask_cpu.index_select(
                -1, key_cache_coords[valid]
            )
        mask_cpu = compact_mask
        k_col = key_cache_coords[None, None, :]
        invalid = ~valid[None, None, :]
    q_coord = query_cache_coords.to("cpu")[:, :, None].to(k_col.dtype)  # [B, Lq, 1]
    delta = q_coord - k_col  # [B, Lq, Lk]
    out_of_band = (delta < 0) | (delta >= sliding_window)  # CPU bool
    if invalid is not None:
        out_of_band = out_of_band | invalid
    band = torch.zeros(out_of_band.shape, dtype=mask.dtype)  # CPU float
    band = band.masked_fill(out_of_band, -torch.inf)
    # Combine on CPU, then move the result to the input's device. Doing the
    # add on-device has been observed to NaN on Spyre in bf16 when the band's
    # -inf lands on an already -inf cell (-inf + -inf): the result poisons the
    # SDPA softmax, giving all-NaN Gemma 4 logits. fp16 happened not to hit this.
    # A finite sentinel (e.g. finfo.min) is not a reliable substitute here — it
    # can overflow once cells are summed. Combining on CPU avoids the issue; the
    # mask retains any restrictions not described by a chunked causal builder.
    orig_device = mask.device
    combined = mask_cpu + band[:, None, :, :]
    return combined.to(orig_device)


# ---------------------------------------------------------------------------
# KV-cache allocation
# ---------------------------------------------------------------------------


def _projection_head_count(proj, config_count, head_dim, *, weight_shard=False):
    """Derive head count from a projection module, falling back to config.

    A gather-output projection returns all heads on each rank even though
    ``out_features`` describes its local weight shard. Weight padding needs
    the shard width; attention, decode masks, and KV caches need the output.
    """
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if proj is None:
        count = int(config_count)
        if count <= 0:
            raise ValueError(f"head count must be positive, got {count}")
        return count
    projection_width = (
        None if weight_shard else getattr(proj, "_spyre_global_out_features", None)
    )
    if projection_width is None:
        projection_width = getattr(proj, "out_features", None)
    if projection_width is None:
        weight = getattr(proj, "weight", None)
        if weight is None:
            count = int(config_count)
            if count <= 0:
                raise ValueError(f"head count must be positive, got {count}")
            return count
        projection_width = weight.shape[0]
    projection_width = int(projection_width)
    if projection_width <= 0 or projection_width % head_dim != 0:
        raise ValueError(
            f"projection width must be a positive multiple of head_dim, "
            f"got width={projection_width}, head_dim={head_dim}"
        )
    return projection_width // head_dim


def _local_query_head_count(model, head_dim):
    """Return the local query-head count (accounts for tensor parallelism)."""
    cfg = text_config(model.config)
    layers = getattr(get_backbone(model), "layers", None)
    self_attn = getattr(layers[0], "self_attn", None) if layers else None
    q_proj = getattr(self_attn, "q_proj", None)
    return _projection_head_count(q_proj, cfg.num_attention_heads, head_dim)


def kv_cache_shapes(model):
    """Resolve per-layer ``(num_kv_heads, head_dim, v_head_dim)`` KV shapes.

    Returns the explicit ``_spyre_kv_shapes`` when set (e.g. Gemma 4), otherwise
    derives a uniform shape from the first layer's projection or config.
    """
    explicit = getattr(model, "_spyre_kv_shapes", None)
    if explicit is not None:
        return list(explicit)

    cfg = text_config(model.config)
    num_layers = cfg.num_hidden_layers
    head_dim = (
        getattr(model, "_spyre_head_dim", None)
        or getattr(cfg, "head_dim", None)
        or cfg.hidden_size // cfg.num_attention_heads
    )
    layers = getattr(get_backbone(model), "layers", None)
    self_attn = getattr(layers[0], "self_attn", None) if layers else None
    k_proj = getattr(self_attn, "k_proj", None)
    num_kv_heads = _projection_head_count(k_proj, cfg.num_key_value_heads, head_dim)
    v_head_dim = getattr(model, "_spyre_v_head_dim", head_dim)
    return [(num_kv_heads, head_dim, v_head_dim) for _ in range(num_layers)]


# Mirrors torch_spyre._inductor.decompositions._SDPA_MAX_SEQUENCE_TILE_SIZE.
_SDPA_MAX_SEQUENCE_TILE_SIZE = 512


def _sdpa_compatible_kv_length(min_length: int) -> int:
    """Round *min_length* up to a multiple of the SDPA KV block size (512)."""
    return (
        math.ceil(min_length / _SDPA_MAX_SEQUENCE_TILE_SIZE)
        * _SDPA_MAX_SEQUENCE_TILE_SIZE
    )


def generation_cache_len(prompt_length: int, max_new_tokens: int) -> int:
    """Compute a compiler-compatible KV cache size for prompt plus generation.

    Callers must pass the padded prefill extent, not the raw prompt length, so
    the first decode position is inside the cache. The base requirement pads
    prompt and generation capacity independently to one stick. The standard
    SDPA lowering stages fixed-size KV blocks, whose extent must divide the
    backing cache tensor. Add the minimum whole-stick padding that satisfies
    that constraint; short generations normally need no extra space, while an
    exact 8K/32K prompt gains one 512-token block.
    """
    padded_prompt = math.ceil(prompt_length / BLOCK_SIZE) * BLOCK_SIZE
    padded_generation = math.ceil(max_new_tokens / BLOCK_SIZE) * BLOCK_SIZE
    return _sdpa_compatible_kv_length(padded_prompt + padded_generation)


def _prefill_cache_inputs(caches, prefill_kv_len, chunked_prefill):
    """Select cache tensors passed to prefill without wrapping one-shot caches."""
    if not chunked_prefill:
        return caches
    return [
        cache[:, :, :prefill_kv_len, :] if cache.ndim == 4 else cache
        for cache in caches
    ]


def _cache_position_first_stl(batch_size, num_kv_heads, max_cache_len, head_dim, dtype):
    """Device layout for a ``[B, n_kv, L, hd]`` cache with ``L`` OUTERMOST on device.

    Indirect access (gather/scatter) requires the indexed dimension — here the
    cache-position dim ``L`` — to sit at *device* position 0. The
    ``SpyreTensorLayout`` decouples the device layout from the logical shape, so
    the cache keeps its natural ``[B, n_kv, L, hd]`` shape (``index_copy`` on dim
    2, SDPA reads it directly) while the device sees ``L`` first.

    Device order is ``[L, n_kv, sticks, B, eps]``: the batch sits between the
    stick-count dim and the elems-per-stick dim. ``stride_map`` gives each device
    dim its stride in the logical row-major tensor.

    Note the logical dim order does NOT control the device order — logically
    permuting the cache moves the indexed dim *further* from device position 0
    (measured: 1 -> 2 -> 3). It has to be stated explicitly here.

    Returns ``None`` when torch-spyre is unavailable (CPU runs), so callers fall
    back to a plain allocation.
    """
    try:
        # Prime torch-spyre autoload before importing torch_spyre._C: calls with
        # the spyre-only device_layout kwarg fail kwarg validation before
        # dispatch, and the STL constructor needs a live RuntimeContext.
        torch.empty(1, device=DEVICE)
        from torch_spyre._C import (  # type: ignore[import-not-found]
            SpyreTensorLayout,
            get_device_dtype,
        )
    except Exception:  # noqa: BLE001 - torch-spyre absent or device unavailable
        return None

    shape = [batch_size, num_kv_heads, max_cache_len, head_dim]
    eps = SpyreTensorLayout(shape, dtype).elems_per_stick()
    sticks = (head_dim + eps - 1) // eps
    return SpyreTensorLayout(
        device_size=[max_cache_len, num_kv_heads, sticks, batch_size, eps],
        stride_map=[
            head_dim,  # L
            max_cache_len * head_dim,  # n_kv
            eps,  # stick count
            num_kv_heads * max_cache_len * head_dim,  # B
            1,  # elems per stick
        ],
        device_dtype=get_device_dtype(dtype),
        valid_elements={
            (0,): max_cache_len,
            (1,): num_kv_heads,
            (2, 4): head_dim,
            (3,): batch_size,
        },
    )


def make_cache_index(start, length, device=None):
    """Destination cache slots ``[start, start + length)`` as an index tensor.

    The ``cache_index`` argument of ``kv_cache_update``. The decode loop uses
    two shapes:

      * prefill     — ``make_cache_index(0, padded_len)`` (whole padded block)
      * decode step — ``make_cache_index(current_cache_len, 1)`` (one token)

    Built on CPU then moved, since ``torch.arange`` falls back to CPU on Spyre
    anyway. Indices are distinct by construction (``index_copy`` with duplicate
    indices has undefined ordering).
    """
    idx = torch.arange(start, start + length, dtype=torch.long)
    return idx.to(device) if device is not None else idx


def allocate_kv_cache_tensor(
    batch_size, num_kv_heads, max_cache_len, head_dim, dtype, device=None
) -> torch.Tensor:
    """Allocate one zeroed KV tensor with a scatter-ready device layout."""
    if device is None:
        device = DEVICE
    on_spyre = torch.device(device).type == "spyre"
    stl = (
        _cache_position_first_stl(
            batch_size, num_kv_heads, max_cache_len, head_dim, dtype
        )
        if on_spyre
        else None
    )
    shape = (batch_size, num_kv_heads, max_cache_len, head_dim)
    if stl is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    cache: torch.Tensor = torch.empty(  # type: ignore[call-overload]
        shape,
        device=torch.device(device),
        device_layout=stl,
        dtype=dtype,
    )
    cache.zero_()
    return cache


def allocate_kv_caches(model, batch_size, max_cache_len, dtype, device=None):
    """Allocate zeroed per-layer key/value caches with a scatter-ready device layout.

    Shapes are unchanged: ``[batch_size, n_kv_heads, max_cache_len, head_dim]``.
    On Spyre the *device* layout is pinned so the cache-position dim lands at
    device position 0, which is what ``kv_cache_update``'s indirect scatter
    requires. The logical shape is untouched, so ``index_copy`` writes dim 2 and
    ``scaled_dot_product_attention`` reads the cache directly — no views, and
    measured relayout-free even when the scatter and attention fuse into one
    graph.

    Honors ``model._spyre_kv_shapes`` (see ``kv_cache_shapes``) so models with
    heterogeneous layer shapes (e.g. Gemma 4's global vs sliding layers) get
    correctly-sized caches per layer. Returns ``(key_caches, value_caches)``
    lists. ``device`` defaults to the module ``DEVICE`` resolved at call time (so
    the conftest CPU patch applies).

    Models that need specialized per-layer capacities may install a
    ``model._spyre_cache_allocator`` hook.
    """
    if device is None:
        device = DEVICE
    if allocator := getattr(model, "_spyre_cache_allocator", None):
        return allocator(model, batch_size, max_cache_len, dtype, device)
    shapes = kv_cache_shapes(model)
    key_caches = [
        allocate_kv_cache_tensor(batch_size, n_kv, max_cache_len, hd, dtype, device)
        for (n_kv, hd, _vhd) in shapes
    ]
    value_caches = [
        allocate_kv_cache_tensor(batch_size, n_kv, max_cache_len, vhd, dtype, device)
        for (n_kv, _hd, vhd) in shapes
    ]
    return key_caches, value_caches


# ---------------------------------------------------------------------------
# Model-agnostic load + generate
# ---------------------------------------------------------------------------


def untie_embedding_and_lm_head(model):
    """If the token-embedding weight and the LM head weight share storage, clone
    the LM head's weight so each can take a different device and Spyre layout.
    """
    head = _get_lm_head(model)
    if head is None and hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
    if head is None:
        return
    if hasattr(model, "get_input_embeddings"):
        embed = model.get_input_embeddings()
    else:
        backbone = get_backbone(model)
        embed = (
            getattr(backbone, "embed_tokens", None)
            or getattr(backbone, "wte", None)
            or getattr(backbone, "embed_in", None)
        )
    if embed is None:
        return
    was_tied = embed.weight.data_ptr() == head.weight.data_ptr()
    model._spyre_lm_head_was_tied = was_tied
    if was_tied:
        # Under TP the weights are already on Spyre after ``from_pretrained``;
        # leave the clone on CPU and let ``_move_to_spyre_with_layout``
        # place it, as on the single-device path.
        cloned = head.weight.detach().to("cpu").clone()
        head.weight = nn.Parameter(cloned, requires_grad=False)
        if hasattr(model, "config"):
            model.config.tie_word_embeddings = False


def get_model_dtype(model: nn.Module) -> torch.dtype:
    """Infer the floating-point dtype of a prepared model from its parameters.

    Used by KV-cache and mask allocators so they match the model dtype
    instead of hardcoding fp16. Falls back to fp16 for empty models.
    """
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float16


def _move_to_spyre_with_layout(model, dtype):
    """Prepare RoPE then transfer the model to Spyre via torch-spyre.

    Layout selection (``dim_order=[1,0]`` for ``nn.Linear`` weights) is owned by
    ``torch_spyre.model_utils.load_model_to_spyre``. This wrapper only handles
    HF-specific RoPE prep before the device move.
    """
    # Propagate dtype to the precomputed RoPE module(s) so the freq cache
    # matches the chosen weight dtype (avoids fp16/bf16 mismatch in
    # apply_rope_matmul when dtype != fp16).
    set_rope_dtype(model, dtype)

    # Build the RoPE rotation cache on CPU now, before any device move. If left
    # to its lazy first-forward build, the construction ops run inside the Spyre
    # graph and corrupt the result (see prebuild_rope_cache). Harmless on CPU.
    prebuild_rope_cache(model)

    model.to(dtype=dtype, device=DEVICE)


def _resolve_tp_plan(
    model_path: str | os.PathLike[str],
    auto_model_cls: Any,
    tp_plan: dict[str, str] | str,
    adapter_module: ModuleType | None,
    trust_remote_code: bool | None = None,
    *,
    subfolder: str = "",
) -> tuple[dict[str, str], PretrainedConfig]:
    """Resolve and translate an HF TP plan to Spyre placement styles.

    The model is instantiated on ``meta`` both to obtain HF's fully-namespaced
    auto plan and to find unplanned Linear/Embedding modules.  Those unplanned
    weights also need explicit placement entries: otherwise Transformers sends
    them through generic ``Tensor.to(spyre)`` and torch-spyre never sees enough
    module semantics to choose the Linear or embedding DMA layout.
    """
    from hf_adapters._model_loading import load_model_config
    from hf_adapters.spyre_tensor_parallel import (
        moe_tp_auto_plan_overrides,
        prepare_spyre_tp_plan,
    )

    # Same subfolder as the weights (load_model_common passes model_subfolder()).
    cfg: PretrainedConfig = load_model_config(
        model_path, subfolder=subfolder, trust_remote_code=trust_remote_code
    )
    with torch.device("meta"):
        probe: PreTrainedModel = auto_model_cls.from_config(cfg)
    auto_plan = tp_plan == "auto"
    if isinstance(tp_plan, str):
        if not auto_plan:
            raise ValueError(f"Expected tp_plan='auto' or a mapping, got {tp_plan!r}")
        plan: dict[str, str] = dict(probe.tp_plan or {})
    else:
        plan = dict(tp_plan)
    cpu_staged_modules: tuple[str, ...] = tuple(
        getattr(adapter_module, "SPYRE_TP_CPU_STAGED_MODULES", ())
    )
    if auto_plan and cpu_staged_modules:
        # CPU-staged MoE adapters need the packed expert TP rules omitted by HF.
        plan.update(moe_tp_auto_plan_overrides(probe))
    replicated_linear_modules = {"lm_head"} if auto_plan else set()
    adapter_replication_policy = getattr(
        adapter_module, "spyre_tp_replicated_linear_modules", None
    )
    if auto_plan and adapter_replication_policy is not None:
        replicated_linear_modules.update(
            adapter_replication_policy(probe, _resolve_tp_size())
        )
    cpu_replication_policy = getattr(
        adapter_module, "spyre_tp_cpu_replicated_modules", None
    )
    cpu_replicated_modules = (
        cpu_replication_policy(probe, _resolve_tp_size())
        if auto_plan and cpu_replication_policy is not None
        else set()
    )
    grouped_colwise_policy = getattr(
        adapter_module, "spyre_tp_grouped_colwise_modules", None
    )
    grouped_colwise_modules = (
        grouped_colwise_policy(probe, _resolve_tp_size())
        if auto_plan and grouped_colwise_policy is not None
        else {}
    )
    plan = prepare_spyre_tp_plan(
        probe,
        plan,
        cpu_staged_modules=cpu_staged_modules,
        cpu_replicated_modules=cpu_replicated_modules,
        # hf-adapters pads/prepares the output projection after loading, and
        # historically keeps the common top-level text embedding replicated.
        # Preserve those auto-plan policies without overriding an explicit
        # caller-provided plan.
        replicated_linear_modules=replicated_linear_modules,
        replicated_embedding_modules=("model.embed_tokens",) if auto_plan else (),
        grouped_colwise_modules=grouped_colwise_modules,
    )
    # Return cfg too so the caller's from_pretrained() can reuse it instead of re-fetching it from the Hub.
    return plan, cfg


def _resolve_tp_size() -> int:
    """Resolve and validate the TP degree required by ``DistributedConfig``."""
    world_size = os.getenv("WORLD_SIZE")
    if world_size is None:
        raise ValueError(
            "tp_size is required when WORLD_SIZE is not set; launch with "
            "torchrun or pass tp_size explicitly"
        )
    try:
        tp_size = int(world_size)
    except ValueError as exc:
        raise ValueError(f"WORLD_SIZE must be an integer, got {world_size!r}") from exc
    return tp_size


@contextmanager
def _without_spyre_allocator_warmup():
    """Skip Transformers' single-allocation cache warmup for Spyre TP loads.

    Flex pre-allocates its device-memory regions, so the caching-allocator
    warmup provides no benefit.  More importantly, Transformers requests one
    allocation as large as all parameters assigned to the rank.  That can
    exceed Flex's 16 GiB per-region limit even though the individual model
    tensors and their aggregate fit comfortably on the device.
    """
    from transformers import modeling_utils

    original = modeling_utils.caching_allocator_warmup
    modeling_utils.caching_allocator_warmup = lambda *_args, **_kwargs: None
    try:
        yield
    finally:
        modeling_utils.caching_allocator_warmup = original


@contextmanager
def _maybe_direct_placement(adapter_module, dtype, requested):
    """Enable direct-to-device placement when the adapter has opted in.

    Yields the placement block, or ``None`` when the load is staged.

    A request for an adapter that has not opted in warns and loads the ordinary
    CPU-staged way rather than failing: the opt-in tracks whether that
    adapter's ``prepare_for_spyre`` has been verified against weights that are
    already on the device, so silently honoring it would trade a slower load
    for wrong results.
    """
    from hf_adapters.spyre_direct_load import (
        _host_filter,
        _host_module_prefixes,
        default_upload_threads,
        spyre_direct_placement,
        supports_direct_load,
    )

    if not requested:
        yield None
        return
    if not supports_direct_load(adapter_module):
        warnings.warn(
            f"direct_to_device=True ignored: {adapter_module.__name__} has not "
            "set SPYRE_SUPPORTS_DIRECT_LOAD. Loading via the host instead.",
            stacklevel=3,
        )
        yield None
        return

    with (
        # Harmless on the CPU device map, but keeps the direct path safe if the
        # warmup ever learns to size itself from the eventual placement.
        _without_spyre_allocator_warmup(),
        spyre_direct_placement(
            device=DEVICE,
            dtype=dtype,
            host_modules=_host_module_prefixes(adapter_module),
            host_filter=_host_filter(adapter_module),
            upload_threads=default_upload_threads(DEVICE),
        ) as block,
    ):
        yield block
    if block is not None and block.placed == 0:
        # The load went through, so the model is correct, but it was staged on
        # the host: Transformers never called the funnel this patch replaces.
        warnings.warn(
            "direct_to_device=True had no effect: no weight reached the "
            "direct-placement funnel, so the model was loaded via the host. "
            "Check that this Transformers version still installs weights "
            "through core_model_loading.set_param_for_module.",
            stacklevel=3,
        )


def _quantization_config(
    model_path: str | os.PathLike[str],
    trust_remote_code: bool | None,
) -> PretrainedConfig | None:
    """The checkpoint's config, read for its ``quantization_config``.

    Returns ``None`` for paths whose config can't be read here (the load
    itself will then report the real problem).
    """
    from hf_adapters._model_loading import load_model_config

    try:
        return load_model_config(model_path, trust_remote_code=trust_remote_code)
    except (OSError, ValueError):
        return None


def load_model_common(
    model_path: str | os.PathLike[str],
    module: ModuleType | None,
    dtype: torch.dtype = torch.float16,
    auto_model_cls: Any = None,
    tp_plan: dict[str, str] | str | None = None,
    trust_remote_code: bool | None = None,
    direct_to_device: bool = False,
    fp8_mode: str | None = None,
) -> PreTrainedModel:
    """Load an HF model.

    Args:
        model_path: HF model path or local directory.
        module: HF model module
        dtype: Weight dtype (default fp16).
        auto_model_cls: HF auto-model class to use (e.g. ``AutoModel``,
            ``AutoModelForCausalLM``). Defaults to ``AutoModel``.
        tp_plan: Optional tensor-parallel plan (e.g. ``"auto"``). When set, HF
            shards the model across the ``torchrun`` process group and
            ``device_map`` is omitted so HF's TP placement is authoritative.
            ``"auto"`` is resolved to an explicit, fully namespaced HF plan
            before loading (see ``_resolve_tp_plan``).
        trust_remote_code: Passed through to the adapter's ``load_hf_model`` (or
            to HF's ``from_pretrained``) so checkpoints shipping custom modeling
            code load only when the caller explicitly opts in.
        direct_to_device: Transfer each weight to Spyre as it is materialized
            instead of staging converted copies of the whole model on the host
            (see ``spyre_direct_load``). Caps peak *anonymous* host memory at
            what waits for the upload threads (about 1 GiB) plus whatever the
            adapter holds back, by also turning off Transformers' checkpoint
            read-ahead for the duration of the load. The saving is for dtype-converting loads (e.g. fp16 from a
            bf16 checkpoint); when the load dtype matches the checkpoint the
            staged path already mmap's and anonymous memory is similar. Opt-in,
            and only honored by adapters that set
            ``SPYRE_SUPPORTS_DIRECT_LOAD``; an adapter with its own
            ``load_hf_model`` loads the staged way, with a warning. Not
            available with ``tp_plan``: the TP styles already load
            shard-by-shard onto the device. After a direct load the model's
            ``_spyre_direct_placed`` is the number of tensors placed.
        fp8_mode: How an FP8 checkpoint is held (ignored for unquantized
            ones). ``None`` (default) means ``$HF_ADAPTERS_FP8_MODE`` if set,
            else ``"dequantize"``. ``"dequantize"`` loads every weight as ``dtype``.
            ``"weight_only"`` keeps the checkpoint's FP8 linear weights in
            memory as ``SpyreFP8Linear`` (about half the bytes) and dequantizes
            them inside ``forward``; same numbers as ``"dequantize"``. With
            ``tp_plan`` each rank keeps only its shard (scales sharded with
            the weight). Not yet available with ``direct_to_device``.

    Raises:
        ValueError: If ``direct_to_device`` is combined with ``tp_plan``, if
            ``fp8_mode`` is unknown, or ``fp8_mode="weight_only"`` is combined
            with ``direct_to_device`` for an FP8 checkpoint.
        SpyreUnsupportedModelError: The checkpoint uses a quantization method
            Spyre can't run (see ``hf_adapters.quantization``).
    """
    from hf_adapters._model_loading import model_subfolder

    if direct_to_device and tp_plan is not None:
        raise ValueError(
            "direct_to_device is not supported with tp_plan: the Spyre TP "
            "styles already slice checkpoints straight onto the device, so "
            "placing whole tensors first would cost device memory and a "
            "lossy fp16 round trip"
        )

    if auto_model_cls is None:
        from transformers import AutoModel

        auto_model_cls = AutoModel

    # FP8 checkpoints are dequantized while loading (see hf_adapters.quantization);
    # unsupported quantization methods raise SpyreUnsupportedModelError here.
    from hf_adapters.quantization import (
        detect_fp8_scheme,
        fp8_load_kwargs,
        resolve_fp8_mode,
    )

    fp8_mode = resolve_fp8_mode(fp8_mode)
    quant_config = _quantization_config(model_path, trust_remote_code)
    quant_kwargs = fp8_load_kwargs(quant_config)
    fp8_scheme = detect_fp8_scheme(quant_config) if fp8_mode == "weight_only" else None
    if fp8_scheme is not None and direct_to_device:
        raise ValueError(
            "fp8_mode='weight_only' is not supported with direct_to_device "
            "yet; use fp8_mode='dequantize'"
        )

    model: PreTrainedModel
    if module is not None and hasattr(module, "load_hf_model"):
        if direct_to_device:
            warnings.warn(
                f"direct_to_device=True ignored: {module.__name__} loads through "
                "its own load_hf_model. Loading via the host instead.",
                stacklevel=2,
            )

        _sig = inspect.signature(module.load_hf_model)
        _kwargs: dict[str, Any] = {}
        if tp_plan is not None:
            if "tp_plan" in _sig.parameters:
                _kwargs["tp_plan"] = tp_plan
            else:
                warnings.warn(
                    f"tp_plan={tp_plan!r} ignored: {module.__name__}.load_hf_model "
                    "does not accept tp_plan. Each rank loads an unsharded model.",
                    stacklevel=2,
                )
        if "trust_remote_code" in _sig.parameters:
            _kwargs["trust_remote_code"] = trust_remote_code
        if quant_kwargs:
            if "quantization_config" in _sig.parameters:
                _kwargs.update(quant_kwargs)
            else:
                warnings.warn(
                    f"{module.__name__}.load_hf_model does not accept "
                    "quantization_config; this quantized checkpoint loads with "
                    "Transformers' defaults and may not be dequantized.",
                    stacklevel=2,
                )
        model = module.load_hf_model(model_path, dtype, **_kwargs)
    elif tp_plan is not None:
        import torch.distributed as dist
        from transformers.distributed import DistributedConfig

        subfolder = model_subfolder(model_path)
        resolved_tp_plan, cfg = _resolve_tp_plan(
            model_path,
            auto_model_cls,
            tp_plan,
            adapter_module=module,
            trust_remote_code=trust_remote_code,
            subfolder=subfolder,
        )
        tp_size = _resolve_tp_size()
        distributed_config = DistributedConfig(
            tp_size=tp_size,
            tp_plan=resolved_tp_plan,
        )
        from hf_adapters.spyre_tensor_parallel import spyre_tp_loading

        if (
            tp_size > 1
            and DEVICE.split(":")[0] == "spyre"
            and not dist.is_initialized()
        ):
            # HF reuses an existing group and binds LOCAL_RANK when creating
            # its mesh. Omit device_id: SpyreCCL cannot split communicators.
            dist.init_process_group(backend="cpu:gloo,spyre:spyreccl")
        with _without_spyre_allocator_warmup(), spyre_tp_loading():
            model = auto_model_cls.from_pretrained(
                model_path,
                subfolder=subfolder,
                config=cfg,
                dtype=dtype,
                distributed_config=distributed_config,
                trust_remote_code=trust_remote_code,
                # HF 5.26 enables Hub kernels by default; they reject Spyre.
                use_kernels=False,
                **quant_kwargs,
            )
    else:
        with _maybe_direct_placement(module, dtype, direct_to_device) as placement:
            # device_map stays "cpu": Transformers keeps the checkpoint slices
            # lazy on the host and the direct-placement wrapper transfers each
            # parameter at its final name. Asking HF for device_map="spyre"
            # instead would pick layouts from pre-conversion checkpoint keys,
            # turn itself off for adapters with host-resident submodules, and
            # run caching_allocator_warmup for the whole rank at once.
            model = auto_model_cls.from_pretrained(
                model_path,
                subfolder=model_subfolder(model_path),
                dtype=dtype,
                device_map="cpu",
                trust_remote_code=trust_remote_code,
                # Preserve stock HF modules for adapter preparation on Spyre.
                use_kernels=False,
                **quant_kwargs,
            )
        if placement is not None:
            model._spyre_direct_placed = placement.placed

    if fp8_scheme is not None:
        # Keep FP8 weights resident: swap the dequantized linears for
        # SpyreFP8Linear built from the checkpoint's own FP8 tensors + scales.
        # Peak host memory is still the dequantized model's (loaded first).
        from hf_adapters.quantization import convert_to_spyre_fp8

        convert_to_spyre_fp8(
            model,
            os.fspath(model_path),
            fp8_scheme,
            subfolder=model_subfolder(model_path),
        )

    model.eval()
    model.requires_grad_(False)
    return model


def _keep_prepared_weights(*args: Any, **kwargs: Any) -> None:
    """Spyre weight sharing and device layouts are final after placement."""


def disable_weight_tying(model: nn.Module) -> None:
    """Make HF tie_weights() a no-op after Spyre placement.

    Transformers resolves sharing when loading the checkpoint. Recomputing it
    from config can replace a distinct output head with the input embedding,
    losing both the trained values and the head's device layout.

    Walk the module tree because a plain nn.Module can own an HF model
    (e.g. Laya's decision model wraps a ModernBERT encoder).
    """
    for submodel in model.modules():
        if isinstance(submodel, PreTrainedModel):
            # A standalone function needs no reference back to the model.
            setattr(submodel, "tie_weights", _keep_prepared_weights)


@contextmanager
def cpu_submodules_on_host(
    model: torch.nn.Module,
    dtype: torch.dtype | None = None,
    *,
    submodule_paths: tuple[str, ...] | None = None,
    preserve_buffers: bool = True,
) -> Iterator[None]:
    """Exclude host helpers from model moves and preserve their buffer values.

    Weights may adopt the requested dtype on CPU. Retaining the original buffer
    tensors also retains precision, integer/bool dtypes, and persistence flags.
    """
    paths: tuple[str, ...] = (
        tuple(getattr(model, "_spyre_cpu_submodules", ()))
        if submodule_paths is None
        else submodule_paths
    )
    saved: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []
    buffers: list[tuple[torch.nn.Module, str, torch.Tensor]] = []
    for path in paths:
        parent_path, _, attr = path.rpartition(".")
        parent: torch.nn.Module = (
            model.get_submodule(parent_path) if parent_path else model
        )
        submod: torch.nn.Module = model.get_submodule(path)
        saved.append((parent, attr, submod))
        if preserve_buffers:
            for owner in submod.modules():
                for name, buffer in owner.named_buffers(recurse=False):
                    buffers.append((owner, name, buffer.cpu()))
    for parent, attr, _ in saved:
        setattr(parent, attr, torch.nn.Module())
    try:
        yield
    finally:
        for parent, attr, submod in saved:
            setattr(parent, attr, submod)
        try:
            for _, _, submod in saved:
                submod.to(device="cpu", dtype=dtype)
        finally:
            for owner, name, buffer in buffers:
                owner._buffers[name] = buffer


def move_model_to_spyre(
    model: PreTrainedModel, module: ModuleType, dtype: torch.dtype
) -> None:
    untie_embedding_and_lm_head(model)
    module.prepare_for_spyre(model)
    # Preserve the loaded CPU dtypes for adapters such as Parakeet.
    cpu_dtype = None if getattr(module, "_preserve_cpu_dtypes", False) else dtype
    with cpu_submodules_on_host(
        model,
        cpu_dtype,
        preserve_buffers=hasattr(model, "_spyre_device_parameter_name"),
    ):
        _move_to_spyre_with_layout(model, dtype)

    # Prevent the HF pipeline from calling model.to("cuda:0") which would
    # displace Spyre-resident weights.  The pipeline skips its device-move
    # when hf_device_map is set (mirrors accelerate-loaded model behaviour).
    if not hasattr(model, "hf_device_map"):
        setattr(model, "hf_device_map", {"": DEVICE})

    disable_weight_tying(model)
    print("Model on Spyre ready.")


# ---------------------------------------------------------------------------
# Generation-parameter resolution
# ---------------------------------------------------------------------------

# Sentinel distinguishing "argument not passed" from an explicit ``None``.
_UNSET = object()


def _normalize_eos_ids(eos):
    """Normalize an EOS spec to a 1-D long tensor of ids, or ``None``.

    Accepts a scalar ``int`` (→ ``[int]``), a list/tuple of ints, an existing
    tensor, or ``None``. Multi-EOS models (Llama-3, Phi-4, Qwen) carry a list;
    older models carry a scalar. Returning a tensor lets the decode loop use
    ``torch.isin`` uniformly instead of ``==`` (which silently collapses to a
    scalar ``bool`` for lists).

    Mirrors stock HF, which does the same scalar/list/tensor → tensor
    normalization and ``torch.isin`` stop check in
    ``transformers.generation.stopping_criteria.EosTokenCriteria``.
    """
    if eos is None:
        return None
    if not isinstance(eos, torch.Tensor):
        if isinstance(eos, int):
            eos = [eos]
        eos = torch.tensor(eos)
    return eos


_SUPPORTED_GENERATION_OPTIONS = {
    "max_length",
    "max_new_tokens",
    "min_new_tokens",
    "do_sample",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "suppress_tokens",
    "begin_suppress_tokens",
    "forced_bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "return_dict_in_generate",
    "output_scores",
    "output_logits",
    "prefill_chunk_size",
    # Decoder-only callers provide the prompt, so these IDs are inert metadata.
    "bos_token_id",
    "decoder_start_token_id",
}
_GENERATION_CONFIG_METADATA = {"_from_model_config", "transformers_version"}
_NEUTRAL_GENERATION_CONFIG = GenerationConfig().to_dict()
_NEUTRAL_GENERATION_CONFIG.update(GenerationConfig._get_default_generation_params())
_NEUTRAL_GENERATION_CONFIG.update(
    output_attentions=False,
    output_hidden_states=False,
)


def _validate_supported_generation_config(cfg):
    """Reject active generation options outside the Spyre loop's allowlist."""
    active = []
    for name, value in cfg.to_dict().items():
        if name in _SUPPORTED_GENERATION_OPTIONS or name in _GENERATION_CONFIG_METADATA:
            continue
        neutral = _NEUTRAL_GENERATION_CONFIG.get(name)
        if value is not None and value != neutral:
            active.append(name)
    if active:
        options = ", ".join(f"`{name}`" for name in sorted(active))
        raise SpyreUnsupportedFeatureError(
            f"The following generation options are not supported on Spyre: {options}"
        )


def _resolve_generation_params(model, generation_config, overrides, model_kwargs):
    """Resolve supported parameters via the stock HF generation-config merge."""
    explicit = {name: value for name, value in overrides.items() if value is not None}
    explicit.update(model_kwargs)
    cfg, unused = model._prepare_generation_config(generation_config, **explicit)
    if unused:
        names = sorted(unused)
        raise ValueError(
            f"The following `model_kwargs` are not used by the model: {names} "
            "(note: typos in the generate arguments will also show up in this list)"
        )
    _validate_supported_generation_config(cfg)

    eos_ids = _normalize_eos_ids(cfg.eos_token_id)
    if eos_ids is not None:
        eos_ids = eos_ids.to(device="cpu", dtype=torch.long).reshape(-1)

    pad_token_id = cfg.pad_token_id
    if pad_token_id is None and eos_ids is not None:
        pad_token_id = eos_ids[0].item()

    return cfg, eos_ids, pad_token_id


def pad_and_position(input_ids, actual_lengths, pad_to_multiple=BLOCK_SIZE):
    """Left-pad ``input_ids`` to ``pad_to_multiple`` and build positions.

    Returns ``(padded_ids, padded_len, prompt_offsets, position_ids)``. Real
    tokens are right-aligned: each row's positions ``0..actual_len-1`` sit at
    padded indices ``prompt_offsets[b]..padded_len-1`` (the decode loop's
    convention). Shared by ``generate`` and the VLM adapters' prefill arms.
    """
    batch_size, prompt_length = input_ids.shape
    if (
        isinstance(pad_to_multiple, bool)
        or not isinstance(pad_to_multiple, int)
        or pad_to_multiple <= 0
        or pad_to_multiple % BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"pad_to_multiple must be a positive multiple of {BLOCK_SIZE}, "
            f"got {pad_to_multiple!r}"
        )
    padded_len = math.ceil(prompt_length / pad_to_multiple) * pad_to_multiple
    block_pad = padded_len - prompt_length
    if block_pad > 0:
        pad = input_ids.new_zeros((batch_size, block_pad))
        input_ids = torch.cat([pad, input_ids], dim=1)

    prompt_offsets = padded_len - actual_lengths  # [B]
    position_ids = torch.zeros((batch_size, padded_len), dtype=torch.long)
    for b in range(batch_size):
        n = actual_lengths[b].item()
        position_ids[b, prompt_offsets[b].item() :] = torch.arange(n)
    return input_ids, padded_len, prompt_offsets, position_ids


@dataclass
class NormalizedGenerationInputs:
    """Block-normalized prompt geometry shared by text and multimodal generation."""

    original_input_ids: torch.Tensor
    input_ids: torch.Tensor
    actual_lengths: torch.Tensor
    padded_len: int
    prompt_offsets: torch.Tensor
    position_ids: torch.Tensor
    valid_spans: tuple[tuple[int, int], ...]
    compact_len: int
    original_shape: tuple[int, int]

    def normalize_token_aligned(self, value, *, pad_value=0):
        """Apply the prompt's span compaction and block padding to side data."""
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                "token-aligned generation inputs must be torch.Tensor values"
            )
        if value.ndim < 2 or tuple(value.shape[:2]) != self.original_shape:
            raise ValueError(
                "token-aligned generation inputs must match input_ids in their first two dimensions"
            )

        value_cpu = value.detach().to("cpu")
        compact_shape = (self.original_shape[0], self.compact_len, *value.shape[2:])
        compact = value_cpu.new_full(compact_shape, pad_value)
        for b, (first, last) in enumerate(self.valid_spans):
            row = value_cpu[b, first:last]
            compact[b, self.compact_len - row.shape[0] :] = row

        block_pad = self.padded_len - self.compact_len
        if block_pad == 0:
            return compact
        pad_shape = (self.original_shape[0], block_pad, *value.shape[2:])
        pad = value_cpu.new_full(pad_shape, pad_value)
        return torch.cat([pad, compact], dim=1)


def normalize_generation_inputs(
    input_ids, attention_mask=None, pad_to_multiple=BLOCK_SIZE
):
    """Validate and normalize tokenized decoder inputs for block generation."""
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor")
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch_size, sequence_length]")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("input_ids must have integer dtype torch.int32 or torch.int64")

    batch_size, sequence_length = input_ids.shape
    if batch_size == 0:
        raise ValueError("input_ids must contain at least one sequence")
    if sequence_length == 0:
        raise ValueError("input_ids sequences must contain at least one token")

    input_ids_cpu = input_ids.detach().to("cpu")
    if attention_mask is None:
        mask = torch.ones_like(input_ids_cpu, dtype=torch.bool)
    else:
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("attention_mask must be a torch.Tensor")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        attention_mask_cpu = attention_mask.detach().to("cpu")
        if not (
            attention_mask_cpu.dtype.is_floating_point
            or attention_mask_cpu.dtype == torch.bool
            or attention_mask_cpu.dtype
            in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        ):
            raise TypeError("attention_mask must have a boolean or numeric dtype")
        is_binary = torch.all((attention_mask_cpu == 0) | (attention_mask_cpu == 1))
        if not is_binary.item():
            raise ValueError("attention_mask values must be 0 or 1")
        mask = attention_mask_cpu.to(dtype=torch.bool)

    actual_lengths = mask.sum(dim=1, dtype=torch.long)
    if torch.any(actual_lengths == 0):
        raise ValueError("each input sequence must contain at least one unmasked token")

    valid_spans = []
    valid_rows = []
    for b in range(batch_size):
        valid_indices = mask[b].nonzero(as_tuple=True)[0]
        first = valid_indices[0].item()
        last = valid_indices[-1].item() + 1
        if last - first != actual_lengths[b].item():
            raise ValueError(
                "attention_mask must contain one contiguous span of unmasked tokens per row"
            )
        valid_spans.append((first, last))
        valid_rows.append(input_ids_cpu[b, first:last])

    compact_len = actual_lengths.max().item()
    compact_ids = input_ids_cpu.new_zeros((batch_size, compact_len))
    for b, valid_ids in enumerate(valid_rows):
        compact_ids[b, compact_len - valid_ids.numel() :] = valid_ids

    padded_ids, padded_len, prompt_offsets, position_ids = pad_and_position(
        compact_ids, actual_lengths, pad_to_multiple
    )
    return NormalizedGenerationInputs(
        original_input_ids=input_ids_cpu,
        input_ids=padded_ids,
        actual_lengths=actual_lengths,
        padded_len=padded_len,
        prompt_offsets=prompt_offsets,
        position_ids=position_ids,
        valid_spans=tuple(valid_spans),
        compact_len=compact_len,
        original_shape=(batch_size, sequence_length),
    )


def generation_begin_index(input_ids_seq_length, forced_bos_token_id):
    """Return stock HF's sequence length for begin-token suppression."""
    begin_index = input_ids_seq_length
    if input_ids_seq_length == 1 and forced_bos_token_id is not None:
        begin_index += 1
    return begin_index


def select_next_token(
    next_logits,
    do_sample,
    temperature,
    top_k,
    top_p,
    suppress_tokens=None,
    begin_suppress_tokens=None,
    forced_bos_token_id=None,
    current_length=None,
    begin_suppress_index=None,
    return_scores=False,
):
    """CPU token selection with supported HF processing and optional scores.

    Returned scores are the fully processed values used for selection: forced
    BOS and token suppression for greedy generation, plus temperature/top-k/top-p
    warping for sampling. ``return_scores=False`` preserves the token-only API
    used by the multimodal generation paths.
    """
    force_bos = forced_bos_token_id is not None and current_length == 1
    suppress_at_begin = begin_suppress_tokens and current_length == begin_suppress_index
    scores = next_logits
    if force_bos:
        scores = torch.full_like(scores, -torch.inf)
        scores[:, forced_bos_token_id] = 0
    elif suppress_tokens or suppress_at_begin:
        scores = scores.clone()
    if suppress_tokens:
        scores[:, suppress_tokens] = -torch.inf
    if suppress_at_begin:
        scores[:, begin_suppress_tokens] = -torch.inf
    if not do_sample:
        tokens = torch.argmax(scores, dim=-1)  # [B]
        return (tokens, scores) if return_scores else tokens
    scores = scores / temperature
    if top_k and top_k > 0:
        v, _ = torch.topk(scores, min(top_k, scores.size(-1)), dim=-1)
        scores[scores < v[:, -1:]] = -torch.inf
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=False)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
        sorted_indices_to_remove[..., -1:] = 0  # keep at least one token
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        scores = scores.masked_fill(indices_to_remove, -torch.inf)
    probs = F.softmax(scores, dim=-1)
    tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]
    return (tokens, scores) if return_scores else tokens


@bench_spec.bench_dispatch
def generate(
    run_forward_fn: Callable[..., torch.Tensor] | None,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    max_new_tokens: int | None = None,
    *,
    attention_mask: torch.Tensor | None = None,
    generation_config: GenerationConfig | None = None,
    max_length: int | None = None,
    min_new_tokens: int | None = None,
    do_sample: bool | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None | object = _UNSET,
    eos_token_id: int | list[int] | None | object = _UNSET,
    timing: bool = False,
    prefill_backbone_fn: Callable[..., torch.Tensor] | None = None,
    prefill_fn: Callable[..., torch.Tensor] | None = None,
    decode_fn: Callable[..., torch.Tensor] | None = None,
    token_aligned_inputs: dict[str, tuple[torch.Tensor, Any]] | None = None,
    streamer: BaseStreamer | None = None,
    **kwargs: Any,
) -> torch.Tensor | GenerateDecoderOnlyOutput:
    """Model-agnostic generation: optional chunked prefill, then token decode.

    When attached to a model via ``auto_spyre_model.py`` (which binds
    ``run_forward_fn`` to the adapter module's ``_run_forward``), callers use
    the stock input and tensor-output shape::

        encoded = tokenizer(["Hello!"], return_tensors="pt", padding=True)
        sequences = model.generate(**encoded, max_new_tokens=32, **kwargs)

    Ordinary contiguous left or right caller padding is removed according to
    ``attention_mask``. Real tokens are then right-aligned and left block-padded
    for the Spyre scheduler. Returned sequences preserve the caller's original
    input prefix and append logical generated tokens; internal block padding is
    never returned. With ``return_dict_in_generate=True``, returns stock HF's
    ``GenerateDecoderOnlyOutput`` and optionally per-step processed ``scores``
    and raw ``logits`` on CPU, cropped to the configured vocabulary size.

    Sampling and stop parameters follow stock-HF precedence:
    ``explicit kwarg > model.generation_config > HF global default``. Leaving a
    sampling knob at ``None`` (the default for ``do_sample``/``temperature``/
    ``top_k``/``top_p``) means "not specified" and defers to the model's
    ``generation_config``, then to HF defaults — so this matches
    ``model.generate()``. Pass a concrete value to force it regardless of
    config (e.g. ``do_sample=False`` for deterministic greedy on a model whose
    config bakes in sampling).

    Length parameters use stock semantics: ``max_new_tokens`` takes precedence,
    while ``max_length`` limits the total caller-visible sequence length. If
    neither is configured, the HF model-agnostic default generates 20 tokens.
    ``min_new_tokens`` suppresses EOS until the requested minimum is reached.

    Args:
        run_forward_fn: ``fn(model, input_ids, position_ids, attn_mask,
            key_caches, value_caches, cache_index)
            -> logits``
        model: Prepared HF model on Spyre (supplies ``generation_config``).
        input_ids: Integer token IDs with shape ``[batch, sequence]``.
        max_new_tokens: Maximum number of continuation tokens.
        attention_mask: Optional binary mask with the same shape as ``input_ids``.
        generation_config: Optional HF ``GenerationConfig`` override.
        max_length: Maximum total returned sequence length.
        min_new_tokens: Minimum continuation length before EOS stopping.
        do_sample: Sampling vs greedy.
        temperature: Sampling temperature.
        top_k: Top-k filtering (0/None disables).
        top_p: Nucleus (top-p) filtering (1.0 disables).
        repetition_penalty: HF score penalty for tokens in the prompt and
            continuation. Omit to use the generation config; pass ``None`` or
            ``1.0`` to disable it for this call.
        eos_token_id: Override stop token(s); scalar or list. Omit to defer to
            generation config; pass ``None`` to disable EOS stopping (matches
            stock ``generate()``).
        timing: Print per-token latency.
        streamer: Optional HF ``BaseStreamer`` (e.g. ``TextIteratorStreamer``);
            receives the prompt, then each selected token. Batch size 1 only.
        prefill_backbone_fn: Optional adapter backbone with the same arguments
            as ``run_forward_fn``, returning hidden states. Text prefill runs
            this for every chunk, then applies the prepared LM head only to
            the last token. Custom ``prefill_fn`` hooks take precedence.
        prefill_fn: Optional complete-prompt hook, called once with normalized
            token IDs, positions, token-aligned inputs, caches and an attention
            mask. Returns logits. Models setting
            ``_spyre_default_prefill_chunk_size`` opt this hook into chunking:
            the mask covers the first query chunk and the explicit
            ``prefill_context: PrefillContext | None`` keyword supplies its
            size and a callback for subsequent masks. All hooks must accept
            this keyword; hooks that do not opt in receive ``None``. The hook
            owns embedding preparation,
            backbone execution for all chunks, and the final LM-head projection.
            Without this opt-in, custom hooks receive a full one-shot mask.
        prefill_chunk_size (via generation_config or kwargs): Query length for
            each prefill chunk when the adapter does not configure one. An
            adapter-configured chunk size takes precedence; an explicit caller
            value is ignored with a warning. Otherwise, adapters may set
            ``_spyre_default_prefill_chunk_size`` for prompts longer than that
            size. Caller kwargs (including None) and generation config override
            this default. Without a chunk size, prefill is one-shot.
    """
    overrides: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "max_length": max_length,
        "min_new_tokens": min_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
    }
    if repetition_penalty is not _UNSET:
        kwargs["repetition_penalty"] = repetition_penalty
    if eos_token_id is not _UNSET:
        kwargs["eos_token_id"] = eos_token_id

    has_default_max_length = (
        max_length is None
        and (generation_config is None or generation_config.max_length is None)
        and model.generation_config.max_length is None
    )
    has_default_min_length = (
        "min_length" not in kwargs
        and (generation_config is None or generation_config.min_length is None)
        and model.generation_config.min_length is None
    )
    cfg, eos_ids, pad_token_id = _resolve_generation_params(
        model, generation_config, overrides, kwargs
    )

    configured_prefill_chunk_size = getattr(model, "_spyre_prefill_chunk_size", None)
    requested_prefill_chunk_size = getattr(cfg, "prefill_chunk_size", None)
    if (
        configured_prefill_chunk_size is not None
        and requested_prefill_chunk_size is not None
    ):
        warnings.warn(
            f"Ignoring prefill_chunk_size={requested_prefill_chunk_size!r}; "
            f"this model requires prefill_chunk_size={configured_prefill_chunk_size!r}.",
            UserWarning,
            stacklevel=2,
        )
    prefill_chunk_size = (
        configured_prefill_chunk_size
        if configured_prefill_chunk_size is not None
        else requested_prefill_chunk_size
    )
    default_prefill_chunk_size: int | None = getattr(
        model, "_spyre_default_prefill_chunk_size", None
    )
    supports_chunked_prefill = (
        prefill_fn is None or default_prefill_chunk_size is not None
    )
    if (
        supports_chunked_prefill
        and prefill_chunk_size is None
        and "prefill_chunk_size" not in kwargs
        and default_prefill_chunk_size is not None
    ):
        # Count real tokens so caller padding cannot turn a short prompt into
        # a large prefill. This default is resolved afresh for each request.
        prompt: NormalizedGenerationInputs = normalize_generation_inputs(
            input_ids, attention_mask
        )
        if prompt.padded_len > default_prefill_chunk_size:
            prefill_chunk_size = default_prefill_chunk_size
    if prefill_chunk_size is not None and (
        isinstance(prefill_chunk_size, bool)
        or not isinstance(prefill_chunk_size, int)
        or prefill_chunk_size <= 0
        or prefill_chunk_size % BLOCK_SIZE != 0
    ):
        raise ValueError(
            f"prefill_chunk_size must be a positive multiple of {BLOCK_SIZE}, "
            f"got {prefill_chunk_size!r}"
        )

    # Custom hooks remain one-shot unless their model opts into chunking.
    chunked_prefill = supports_chunked_prefill and prefill_chunk_size is not None
    pad_to_multiple = (
        prefill_chunk_size or BLOCK_SIZE
        if supports_chunked_prefill
        else _SDPA_MAX_SEQUENCE_TILE_SIZE
    )
    normalized = normalize_generation_inputs(
        input_ids, attention_mask, pad_to_multiple=pad_to_multiple
    )
    # Guard for models with a fixed table of learned position embeddings (e.g., GPT-2).
    # Spyre may not raise on an invalid lookup, so we guard on the table size
    # declared by the adapter.
    position_table_size: int | None = getattr(model, "_spyre_position_table_size", None)
    if position_table_size is not None and normalized.compact_len > position_table_size:
        raise ValueError(
            f"{model.config.model_type} prompt has {normalized.compact_len} tokens, "
            f"but its learned position table has only {position_table_size} rows."
        )
    orig_input_ids = normalized.original_input_ids
    input_ids = normalized.input_ids
    padded_len = normalized.padded_len
    prompt_offsets = normalized.prompt_offsets
    position_ids = normalized.position_ids
    normalized_token_inputs = {
        name: normalized.normalize_token_aligned(value, pad_value=pad_value)
        for name, (value, pad_value) in (token_aligned_inputs or {}).items()
    }

    input_length = orig_input_ids.shape[1]
    # These methods come from HF's generation mixin, not PreTrainedModel.
    assert callable(model._prepare_generated_length)
    assert callable(model._validate_generated_length)
    cfg = model._prepare_generated_length(
        generation_config=cfg,
        has_default_max_length=has_default_max_length,
        has_default_min_length=has_default_min_length,
        model_input_name="input_ids",
        input_ids_length=input_length,
        inputs_tensor=orig_input_ids,
    )
    model._validate_generated_length(
        cfg,
        input_ids_length=input_length,
        has_default_max_length=has_default_max_length,
    )
    effective_max_new_tokens = cfg.max_length - input_length
    min_new_tokens = cfg.min_new_tokens or 0
    begin_suppress_index = generation_begin_index(input_length, cfg.forced_bos_token_id)

    if prefill_fn is None and prefill_backbone_fn is None and run_forward_fn is None:
        raise ValueError(
            "run_forward_fn, prefill_backbone_fn or prefill_fn must be provided"
        )
    if decode_fn is None and run_forward_fn is None and effective_max_new_tokens > 1:
        raise ValueError("run_forward_fn or decode_fn must be provided")

    batch_size = input_ids.shape[0]
    vocab_size = text_config(model.config).vocab_size
    repetition_processor = None
    if cfg.repetition_penalty not in (None, 1.0):
        leading_padding = [first for first, _ in normalized.valid_spans]
        repetition_processor = RepetitionPenaltyLogitsProcessor(
            cfg.repetition_penalty,
            prompt_ignore_length=(
                torch.tensor(leading_padding) if any(leading_padding) else None
            ),
        )
        token_history = orig_input_ids.new_empty(
            (batch_size, cfg.max_length), dtype=torch.long
        )
        token_history[:, :input_length] = orig_input_ids
    collect_scores = bool(cfg.return_dict_in_generate and cfg.output_scores)
    collect_logits = bool(cfg.return_dict_in_generate and cfg.output_logits)
    generation_scores = []
    generation_logits = []

    max_cache_len = generation_cache_len(padded_len, effective_max_new_tokens)
    # Use the existing one-chunk cache handoff for an automatic compact text
    # prompt when the decode budget would enlarge the prefill KV extent.
    # Do not alter explicit options or custom prefill hooks.
    if (
        not chunked_prefill
        and prefill_fn is None
        and getattr(model, "_spyre_bound_compact_prefill_kv", False)
        and "prefill_chunk_size" not in kwargs
        and max_cache_len > _sdpa_compatible_kv_length(padded_len)
    ):
        prefill_chunk_size = padded_len
        chunked_prefill = True

    query_chunk_size = prefill_chunk_size if chunked_prefill else padded_len
    assert query_chunk_size is not None

    prefill_kv_len = (
        _sdpa_compatible_kv_length(padded_len) if chunked_prefill else max_cache_len
    )
    # Compact-cache state needs the left-padding offsets so its runtime attention
    # mask can exclude padding after prompt rows move to anchored coordinates.
    model._spyre_prompt_offsets = prompt_offsets
    # Specialized cache allocators and prefill/decode state transitions need the
    # padded prompt extent before caches are allocated. Keep this as host metadata;
    # it is not an input to compiled graphs.
    model._spyre_padded_prompt_len = padded_len
    # Specialized cache allocators can use the active chunk geometry to keep
    # local-attention caches bounded during prefill. Store None for one-shot
    # prefill so an earlier generate call cannot leave stale chunk metadata.
    setattr(
        model,
        "_spyre_active_prefill_chunk_size",
        query_chunk_size if chunked_prefill else None,
    )

    # Initialize empty KV caches. Per-layer shapes come from the model
    # (``_spyre_kv_shapes``) for heterogeneous architectures like Gemma 4,
    # otherwise a single uniform shape derived from the config.
    # Match KV cache and mask dtype to the model's weight dtype.
    model_d_type = get_model_dtype(model)
    key_caches, value_caches = allocate_kv_caches(
        model, batch_size, max_cache_len, model_d_type
    )

    # Decode state. Every decode step writes exactly one token at
    # ``current_cache_len``, so generated tokens are contiguous from ``padded_len``.
    previous_tokens = None
    current_cache_len = padded_len

    if streamer is not None:
        if batch_size > 1:
            raise ValueError("`streamer` supports batch size 1 only")
        streamer.put(orig_input_ids.cpu())

    times_list = []
    finished = torch.zeros(batch_size, dtype=torch.bool)
    generated_columns = []

    def _run_prefill(kc, vc):
        """Step 0: fill ``kc``/``vc`` from the prompt; return last-token logits on CPU."""
        # Keep prefill independent of the larger decode capacity.  Most
        # prompt lengths remain square (including exact 8K/32K); irregular
        # lengths gain only enough inactive KV columns for the selected
        # compiler block to divide Lk.  These prefix views share storage,
        # so in-place KV updates still seed the full decode caches.
        # Preserve the original tensors for one-shot prefill. Even a
        # full-extent slice is a view, and an in-place compiled update
        # through that view does not reliably seed the tensors consumed by
        # decode on Spyre.
        prefill_key_caches = _prefill_cache_inputs(kc, prefill_kv_len, chunked_prefill)
        prefill_value_caches = _prefill_cache_inputs(
            vc, prefill_kv_len, chunked_prefill
        )
        prefill_context: PrefillContext | None = None
        if supports_chunked_prefill:
            prefill_mask_builder = _ChunkedPrefillMaskBuilder(
                batch_size,
                query_chunk_size,
                prefill_kv_len,
                prompt_offsets,
                dtype=model_d_type,
                device=DEVICE,
            )
            prefill_mask = prefill_mask_builder.build(0)
            prefill_context = PrefillContext(
                chunk_size=query_chunk_size,
                build_attention_mask=prefill_mask_builder.build,
            )
        else:
            prefill_mask = build_prefill_mask(
                batch_size,
                padded_len,
                prefill_kv_len,
                prompt_offsets,
                dtype=model_d_type,
            )
        if prefill_fn is not None:
            logits = prefill_fn(
                model=model,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=prefill_mask,
                key_caches=prefill_key_caches,
                value_caches=prefill_value_caches,
                cache_index=make_cache_index(0, padded_len, DEVICE),
                prefill_context=prefill_context,
                **normalized_token_inputs,
            )
        else:
            assert prefill_context is not None
            text_prefill_fn = prefill_backbone_fn or run_forward_fn
            assert text_prefill_fn is not None
            for rows, chunk_mask, chunk_index in prefill_context.chunks(
                padded_len, prefill_mask, device=DEVICE
            ):
                prefill_output = text_prefill_fn(
                    model,
                    input_ids[:, rows].to(DEVICE),
                    position_ids[:, rows].to(DEVICE),
                    chunk_mask,
                    prefill_key_caches,
                    prefill_value_caches,
                    cache_index=chunk_index,
                )
            # Every chunk must populate KV, but only the final prompt
            # token needs a vocabulary projection for generation.
            logits = (
                run_lm_head(model, prefill_output, logits_to_keep=1)
                if prefill_backbone_fn is not None
                else prefill_output
            )
        # Only the last chunk's final-token logits matter for next-token
        # selection. Slice on Spyre so the D2H copy transfers [B, V]
        # instead of the full [B, S, V] prefill output.
        next_logits = logits[:, -1, :].to("cpu")
        return next_logits

    bench = bench_spec.active()
    for i in range(effective_max_new_tokens):
        t0 = time.time()

        if bench is not None:
            bench.begin_step(i)

        if i == 0:
            # --- PREFILL ---
            # Keep prefill independent of the larger decode capacity.  Most
            # prompt lengths remain square (including exact 8K/32K); irregular
            # lengths gain only enough inactive KV columns for the selected
            # compiler block to divide Lk.  These prefix views share storage,
            # so in-place KV updates still seed the full decode caches.
            # Preserve the original tensors for one-shot prefill. Even a
            # full-extent slice is a view, and an in-place compiled update
            # through that view does not reliably seed the tensors consumed by
            # decode on Spyre.

            # for recurrent models reusing same cache might produce dirty logits
            def _reset_caches():
                seen = set()
                for caches in (*key_caches, *value_caches):
                    if caches is not None and id(caches) not in seen:
                        seen.add(id(caches))
                        caches.zero_()

            if bench is not None and bench.phase == "prefill":
                next_logits = bench.replay(
                    lambda: _run_prefill(key_caches, value_caches),
                    reset_fn=_reset_caches,
                )
            else:
                next_logits = _run_prefill(key_caches, value_caches)
            current_cache_len = padded_len

        else:
            # --- DECODE: one token in, one cache slot written ---
            # The token to feed is the one selected by the previous step.
            assert previous_tokens is not None
            next_input = previous_tokens.unsqueeze(1).to(DEVICE)
            # Absolute position of that token per sequence: it follows the
            # prompt's real tokens plus everything generated so far. Equivalent to
            # its cache column minus the sequence's left-padding offset.
            decode_pos = (current_cache_len - prompt_offsets).unsqueeze(1)  # [B, 1]
            # Guard for adapters with a fixed learned position table (currently GPT-2).
            # After filling the table, only one more token can be predicted.
            if (
                position_table_size is not None
                and normalized.compact_len + i > position_table_size
            ):
                # Finished sequences still participate in the batched lookup.
                # Their output is discarded, so row 0 is safe while others continue.
                decode_pos.masked_fill_(finished[:, None], 0)
                if (decode_pos >= position_table_size).any():
                    raise ValueError(
                        f"{model.config.model_type} cannot decode position {position_table_size}: "
                        f"its learned position table has {position_table_size} rows. "
                        "Shorten the prompt or request fewer new tokens."
                    )
            decode_mask = build_decode_mask(
                batch_size,
                max_cache_len,
                current_cache_len,
                prompt_offsets,
                dtype=model_d_type,
            )
            if decode_mask_heads := getattr(
                model, "_spyre_decode_mask_num_heads", None
            ):
                decode_mask = _materialize_decode_mask_heads(
                    decode_mask, decode_mask_heads
                )
            cache_index = make_cache_index(current_cache_len, 1, DEVICE)
            if decode_fn is None:
                logits = run_forward_fn(  # type: ignore[misc]
                    model,
                    next_input,
                    decode_pos.to(DEVICE),
                    decode_mask.to(DEVICE),
                    key_caches,
                    value_caches,
                    cache_index=cache_index,
                )
            else:
                logits = decode_fn(
                    model=model,
                    input_ids=next_input,
                    position_ids=decode_pos.to(DEVICE),
                    attention_mask=decode_mask.to(DEVICE),
                    key_caches=key_caches,
                    value_caches=value_caches,
                    cache_index=cache_index,
                )
            # Keep the transfer shape consistent with prefill. Decode normally
            # has S == 1, but slicing first avoids copying unused rows for any
            # adapter that returns a wider decode output.
            next_logits = logits[:, -1, :].to("cpu")
            current_cache_len += 1

        # Crop away Spyre LM-head padding before exposing logits or selecting a
        # token. Stock generation only sees the model's configured vocabulary.
        # Upcast to float32, mirroring HF behavior.
        raw_next_logits = next_logits[:, :vocab_size].float()
        if collect_logits:
            generation_logits.append(raw_next_logits)

        # Token selection (CPU). Match HF's MinNewTokensLengthLogitsProcessor
        # by suppressing every EOS id until the minimum continuation is emitted.
        processed_logits = raw_next_logits
        if repetition_processor is not None:
            processed_logits = repetition_processor(
                token_history[:, : input_length + i], processed_logits
            )
        if eos_ids is not None and i < min_new_tokens:
            processed_logits = processed_logits.clone()
            processed_logits[:, eos_ids] = -torch.inf
        next_tokens, processed_scores = select_next_token(
            processed_logits,
            cfg.do_sample,
            cfg.temperature,
            cfg.top_k,
            cfg.top_p,
            cfg.suppress_tokens,
            cfg.begin_suppress_tokens,
            cfg.forced_bos_token_id,
            current_length=input_length + i,
            begin_suppress_index=begin_suppress_index,
            return_scores=True,
        )
        if collect_scores:
            generation_scores.append(processed_scores)
        if timing:
            times_list.append(time.time() - t0)
        if bench:
            if bench.phase == "decode":
                bench.end_region()
            bench.step(i, time.time() - t0)

        # Finished rows emit padding while unfinished rows continue. Mask using
        # the previous state so the first EOS token remains in the output.
        if finished.any():
            if pad_token_id is None:
                raise ValueError(
                    "pad_token_id must be configured when batch rows finish at different steps"
                )
            next_tokens = next_tokens.masked_fill(finished, pad_token_id)
        generated_columns.append(next_tokens.clone())
        if repetition_processor is not None:
            token_history[:, input_length + i] = next_tokens
        previous_tokens = next_tokens
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        if eos_ids is not None:
            finished |= torch.isin(next_tokens, eos_ids)

        if finished.all():
            break

    if streamer is not None:
        streamer.end()

    if timing and times_list:
        print(f"\nFirst-token latency: {times_list[0] * 1000:.3f} ms")
        if len(times_list) > 1:
            avg = sum(times_list[1:]) / len(times_list[1:])
            print(f"Avg next-token latency: {avg * 1000:.3f} ms")
        print("Per-token: " + ", ".join(f"{t * 1000:.1f}" for t in times_list) + " ms")

    if generated_columns:
        generated_ids = torch.stack(generated_columns, dim=1)
        sequences = torch.cat([orig_input_ids, generated_ids], dim=1).to(torch.long)
    else:
        sequences = orig_input_ids.to(torch.long)
    if not cfg.return_dict_in_generate:
        return sequences
    return GenerateDecoderOnlyOutput(
        sequences=sequences,  # type: ignore[arg-type]
        scores=tuple(generation_scores) if generation_scores else None,
        logits=tuple(generation_logits) if generation_logits else None,  # type: ignore[arg-type]
        cache=None,
    )


# ---------------------------------------------------------------------------
# Standard GQA adapter helpers
# ---------------------------------------------------------------------------


class DenseAttention:
    """Dense SDPA with adapter-owned KV-cache updates."""

    def __init__(self, scale):
        self.scale = scale

    def __call__(self, q, k, v, mask, key_cache, value_cache, cache_index):
        # A cache-free embedding prefill attends to the projected keys and values.
        if key_cache is None and value_cache is None and cache_index is None:
            key_cache, value_cache = k, v
        else:
            key_cache, value_cache = kv_cache_update(
                k, v, key_cache, value_cache, cache_index
            )
        output = F.scaled_dot_product_attention(
            q,
            key_cache,
            value_cache,
            attn_mask=mask,
            dropout_p=0.0,
            scale=self.scale,
            enable_gqa=True,
        )
        return output, key_cache, value_cache


def compile_block(function, runtime=None):
    """Compile immediately, or defer compilation to an external runtime."""
    if runtime is None:
        return torch.compile(function, dynamic=False)
    return runtime.wrap(function)


def project_standard_gqa(attn, hidden_states, selected_freqs):
    """Shared Q/K/V projections and Spyre RoPE, independent of KV-cache ownership."""
    bsz, seq_len, _ = hidden_states.shape
    q = attn.q_proj(hidden_states).view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(hidden_states).view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
    v = (
        attn.v_proj(hidden_states)
        .view(bsz, seq_len, -1, getattr(attn, "v_head_dim", attn.head_dim))
        .transpose(1, 2)
    )
    if (clip_qkv := getattr(attn, "clip_qkv", None)) is not None:
        q = q.clamp(min=-clip_qkv, max=clip_qkv)
        k = k.clamp(min=-clip_qkv, max=clip_qkv)
        v = v.clamp(min=-clip_qkv, max=clip_qkv)
    if (q_norm := getattr(attn, "q_norm", None)) is not None:
        q = q_norm(q)
    if (k_norm := getattr(attn, "k_norm", None)) is not None:
        k = k_norm(k)
    return apply_rope_matmul(q, selected_freqs), apply_rope_matmul(k, selected_freqs), v


class StandardGQAAttention(nn.Module):
    """Standard GQA attention split into projection and attention regions."""

    def __init__(self, attn, runtime=None):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj
        self.o_proj = attn.o_proj
        self.head_dim = attn.head_dim
        self.v_head_dim = getattr(attn, "v_head_dim", attn.head_dim)
        self.scaling = attn.scaling
        self.clip_qkv = getattr(getattr(attn, "config", None), "clip_qkv", None)
        self.executor = (
            DenseAttention(self.scaling) if runtime is None else runtime.attention(attn)
        )

    def pre_attn(self, hidden_states, selected_freqs):
        return project_standard_gqa(self, hidden_states, selected_freqs)

    def attn_core(self, q, k, v, attn_mask, key_cache, value_cache, cache_index):
        bsz, _, seq_len, _ = q.shape
        attn_out, key_cache, value_cache = self.executor(
            q, k, v, attn_mask, key_cache, value_cache, cache_index
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), key_cache, value_cache

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        q, k, v = self.pre_attn(hidden_states, selected_freqs)
        return self.attn_core(q, k, v, attn_mask, key_cache, value_cache, cache_index)


class StandardGQABlock(nn.Module):
    """Standard GQA block compiled as one graph by its factory."""

    def __init__(self, layer, is_res_mul: bool | None = None, runtime=None):
        super().__init__()
        self.self_attn = StandardGQAAttention(layer.self_attn, runtime)
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.residual_multiplier = layer.residual_multiplier if is_res_mul else None
        self.train(layer.training)

    def _region_pre_attn(self, hidden_states, selected_freqs):
        h = self.input_layernorm(hidden_states)
        return self.self_attn.pre_attn(h, selected_freqs)

    def _region_attention_tail(
        self, hidden_states, q, k, v, key_cache, value_cache, attn_mask, cache_index
    ):
        attn_out, key_cache, value_cache = self.self_attn.attn_core(
            q, k, v, attn_mask, key_cache, value_cache, cache_index
        )

        if self.residual_multiplier is None:
            h = hidden_states + attn_out
        else:
            h = hidden_states + attn_out * self.residual_multiplier

        residual = h
        h = self.post_attention_layernorm(h)
        h = self.mlp(h)
        if self.residual_multiplier is None:
            h = residual + h
        else:
            h = residual + h * self.residual_multiplier
        return h, key_cache, value_cache

    def forward(
        self,
        hidden_states,
        selected_freqs,
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        q, k, v = self._region_pre_attn(hidden_states, selected_freqs)
        return self._region_attention_tail(
            hidden_states, q, k, v, key_cache, value_cache, attn_mask, cache_index
        )


def make_standard_gqa_block(layer, is_res_mul: bool | None = None):
    """Build and compile one complete standard GQA block."""
    return torch.compile(StandardGQABlock(layer, is_res_mul), dynamic=False)


def prepare_standard_gqa_blocks(layers, is_res_mul: bool | None = None, runtime=None):
    """Replace decoder layers with registered, fully compiled Spyre blocks."""
    blocks = []
    for i, layer in enumerate(list(layers)):
        block = StandardGQABlock(layer, is_res_mul, runtime)
        layers[i] = block
        blocks.append(compile_block(block, runtime))
    return blocks


def make_decoder_block(
    *,
    q_proj,
    k_proj,
    v_proj,
    o_proj,
    attn_ln,
    ffn_in,
    act,
    ffn_out,
    ffn_ln,
    num_heads,
    head_dim,
    scale,
    pre_ln=True,
    query_scale=None,
    attention=None,
    runtime=None,
):
    """Compiled causal-decoder block for non-RoPE (learned-abs-pos) models.

    Shared by GPT-2 and OPT. These have the standard-GQA block *shape* (pre/post-LN, KV cache,
    causal SDPA, residual + FFN tail) but differ from ``make_standard_gqa_block``
    in three ways, and from each other only in *where* their modules live — so,
    like ``make_encoder_block``, adapters resolve their own module layout and
    pass it in by keyword.

    Differences from ``make_standard_gqa_block``:
      - **no RoPE** — positions are learned absolute (added to the token
        embeddings in the backbone), so ``selected_freqs`` is accepted for
        signature parity with the generate/test harness and ignored;
      - **MHA** — kv heads == attention heads;
      - **explicit ``scale``** and a configurable ``pre_ln`` LN placement
        (``True`` = norm before each sublayer, as in GPT-2 / BLOOM / OPT≥1.3B;
        ``False`` = norm after, as in OPT-350m). ``query_scale`` optionally
        applies the factor directly to Q before SDPA, preserving OPT's stock
        floating-point operation order while using ``scale=1.0`` in SDPA.

    Block signature matches the decoder harness::

        block_forward(hidden_states, selected_freqs, attn_mask,
                      key_cache, value_cache, cache_index)
                      -> (h, key_cache, value_cache)

    Dropout is skipped — these adapters are eval-only. ``act`` is the (possibly
    patched) activation module; the FFN is passed decomposed as
    ``ffn_out(act(ffn_in(x)))`` rather than as a single module, since some
    models (OPT) have no wrapping MLP module.
    """
    executor = DenseAttention(scale) if attention is None else attention

    def block_forward(
        hidden_states,
        selected_freqs,  # unused — non-RoPE; kept for signature parity
        attn_mask,
        key_cache,
        value_cache,
        cache_index,
    ):
        # --- attention sublayer ---
        residual = hidden_states
        h = attn_ln(hidden_states) if pre_ln else hidden_states

        bsz, seq_len, _ = h.shape
        q = q_proj(h)
        if query_scale is not None:
            q = q * query_scale
        q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

        attn_out, key_cache, value_cache = executor(
            q, k, v, attn_mask, key_cache, value_cache, cache_index
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = o_proj(attn_out)

        h = residual + attn_out
        if not pre_ln:
            h = attn_ln(h)

        # --- FFN sublayer ---
        residual = h
        f = ffn_ln(h) if pre_ln else h
        f = ffn_out(act(ffn_in(f)))
        h = residual + f
        if not pre_ln:
            h = ffn_ln(h)

        return h, key_cache, value_cache

    return compile_block(block_forward, runtime)


def standard_gqa_backbone_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Standard GQA backbone: embedding, RoPE, compiled blocks, norm.

    Returns ``last_hidden_state`` (no ``lm_head``). Used directly by embedding
    callers; wrapped by ``standard_gqa_forward`` for causal-LM callers.
    """
    h = embed_text_tokens(model, input_ids)

    selected_freqs = model._spyre_rope(h, position_ids)

    for i, compiled_block in enumerate(model._spyre_compiled_blocks):
        h, key_caches[i], value_caches[i] = compiled_block(
            h,
            selected_freqs,
            attn_mask,
            key_caches[i],
            value_caches[i],
            cache_index,
        )

    h = model._spyre_compiled_norm(h)
    return h


def standard_gqa_forward(
    model,
    input_ids,
    position_ids,
    attn_mask,
    key_caches,
    value_caches,
    cache_index,
):
    """Standard GQA causal-LM forward: backbone + LM head."""
    h = standard_gqa_backbone_forward(
        model,
        input_ids,
        position_ids,
        attn_mask,
        key_caches,
        value_caches,
        cache_index,
    )
    return run_lm_head(model, h)


# ---------------------------------------------------------------------------
# Encoder-only forward (BERT-family: no RoPE, no KV cache)
# ---------------------------------------------------------------------------


def validate_external_encoder(model, runtime, *, absolute_positions=True):
    """Check shared encoder constraints before external-runtime preparation."""
    if runtime is None:
        return
    cfg = model.config
    if getattr(cfg, "is_decoder", False) or getattr(cfg, "add_cross_attention", False):
        raise ValueError("Encoder execution requires bidirectional self-attention")
    if (
        absolute_positions
        and getattr(cfg, "position_embedding_type", "absolute") != "absolute"
    ):
        raise ValueError("Encoder execution requires absolute positions")
    if not absolute_positions:
        if runtime.max_model_len > cfg.max_position_embeddings:
            raise ValueError("max_model_len exceeds the encoder context limit")
        return
    emb = get_backbone(model).embeddings
    padding_idx = emb.position_embeddings.padding_idx
    offset = padding_idx + 1 if padding_idx is not None else 0
    if runtime.max_model_len + offset > emb.position_embeddings.num_embeddings:
        raise ValueError("max_model_len exceeds the encoder position table")


def fairseq_position_ids(input_ids: torch.Tensor, padding_idx: int) -> torch.Tensor:
    """fairseq-style positions: real tokens start at ``padding_idx + 1``.

    Mirrors ``create_position_ids_from_input_ids`` in modeling_xlm_roberta /
    modeling_mpnet so the position_embeddings lookup matches stock HF exactly.
    Padding slots map to ``padding_idx``; the attention mask zeros them out
    later, so the embedding picked there is irrelevant.

    Comparisons, prefix sum, and selection stay on the input device when Spyre
    supports native int32 cumsum.
    """
    if input_ids.device.type == "spyre" and not torch.compiler.is_compiling():
        return _compiled_fairseq_position_ids(input_ids, padding_idx)
    is_token = input_ids != padding_idx
    counts = is_token.to(torch.int32)
    incremental = torch.cumsum(counts, dim=1, dtype=torch.int32)
    positions = incremental * counts
    if input_ids.device.type == "spyre":
        return positions + padding_idx
    return (positions.long() + padding_idx).to(DEVICE)


_compiled_fairseq_position_ids = torch.compile(
    fairseq_position_ids, dynamic=False, fullgraph=True
)


def make_encoder_block(
    *,
    attn_module,
    q_proj,
    k_proj,
    v_proj,
    o_proj,
    attn_ln,
    ffn_in,
    act,
    ffn_out,
    out_ln,
    num_heads,
    head_dim,
    runtime=None,
    layer_idx=None,
    position_bias=None,
):
    """Compile a bidirectional encoder block (MHA + post-LN + FFN + post-LN).

    Shared by ``hf_bert`` and ``hf_mpnet``. The two architectures differ only
    in *where* their projection / LN modules live (e.g. BERT's
    ``attention.self.query`` vs MPNet's ``attention.attn.q``); the compiled
    forward body is identical, so adapters resolve the modules and pass them
    in by keyword.

    Block signature (no KV cache, no RoPE):

        block_forward(hidden_states, attn_mask) -> hidden_states

    ``attn_module`` is the model's attention submodule (``attention.self`` for
    BERT-style, ``attention.attn`` for MPNet-style). It's read for
    ``_spyre_orig_head_dim`` — the marker ``pad_attention_heads_simple`` sets
    when it pads. When present, SDPA scales by ``1/sqrt(orig)`` instead of the
    default ``1/sqrt(padded)`` so the unpadded entries get the correct scale.

    Dropout is skipped — these adapters are eval-only.
    """
    sdpa_scale = getattr(attn_module, "_spyre_orig_head_dim", head_dim) ** -0.5
    from hf_adapters.execution import AttentionSpec

    attention = None
    if runtime is not None:
        attention = runtime.register_attention(
            AttentionSpec(
                layer_idx,
                num_heads,
                num_heads,
                head_dim,
                sdpa_scale,
                is_causal=False,
                uses_cache=False,
                position_bias=position_bias,
            )
        )

    def block_forward(hidden_states, attn_mask):
        bsz, seq_len, _ = hidden_states.shape

        # ``.contiguous()`` after the transpose is REQUIRED on Spyre: the fused
        # lowering of ``transpose(1, 2) -> scaled_dot_product_attention`` reads
        # the non-contiguous (transposed) q/k/v with the wrong stick layout and
        # returns garbage (per-token cosine ~0 vs CPU). No-op on CPU.
        q = (
            q_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            k_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            v_proj(hidden_states)
            .view(bsz, seq_len, num_heads, head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        if attention is None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=sdpa_scale,
            )
        else:
            attn_out, _, _ = attention(q, k, v, attn_mask, None, None, None)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)

        attn_out = o_proj(attn_out)
        hidden_states = attn_ln(attn_out + hidden_states)

        ffn_h = act(ffn_in(hidden_states))
        ffn_h = ffn_out(ffn_h)
        hidden_states = out_ln(ffn_h + hidden_states)

        return hidden_states

    return compile_block(block_forward, runtime)


def make_vision_encoder_block(
    *,
    q_proj: torch.nn.Module,
    k_proj: torch.nn.Module,
    v_proj: torch.nn.Module,
    o_proj: torch.nn.Module,
    layer_norm1: torch.nn.Module,
    layer_norm2: torch.nn.Module,
    ffn_in: torch.nn.Module,
    act: Callable[[torch.Tensor], torch.Tensor],
    ffn_out: torch.nn.Module,
    num_heads: int,
    head_dim: int,
    scale: float,
) -> Callable[..., torch.Tensor]:
    """Compile a **pre-LN** bidirectional vision-transformer block (SigLIP/CLIP).

    Counterpart of ``make_encoder_block`` (which is post-LN, BERT-style). A
    SigLIP/CLIP encoder layer normalizes *before* each sub-block and adds the
    residual *after*:

        h = h + o_proj(SDPA(qkv(layer_norm1(h))))
        h = h + ffn_out(act(ffn_in(layer_norm2(h))))

    There is no KV cache. By default every patch attends to every patch;
    callers can pass an attention mask for text tokens or padded sequences.

    Args:
        q_proj/k_proj/v_proj/o_proj: per-head attention projections
            (``self_attn.{q,k,v,out}_proj``). Already head-padded if needed.
        layer_norm1: pre-attention LayerNorm. layer_norm2: pre-MLP LayerNorm.
        ffn_in/act/ffn_out: MLP (``fc1`` → activation → ``fc2``).
        num_heads: attention head count. head_dim: per-head dim (post-padding).
        scale: SDPA scale (``1/sqrt(orig_head_dim)`` — pass the *original* dim
            when heads were zero-padded so padded entries don't change the
            softmax temperature).
    """

    def block_forward(
        hidden_states: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        residual = hidden_states
        h = layer_norm1(hidden_states)
        q = q_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v_proj(h).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = o_proj(attn_out)
        hidden_states = residual + attn_out

        residual = hidden_states
        h = layer_norm2(hidden_states)
        h = ffn_out(act(ffn_in(h)))
        hidden_states = residual + h

        return hidden_states

    return torch.compile(block_forward, dynamic=False)


def add_token_type_embedding(h, emb, token_type_ids):
    """Add the token-type embedding, special-casing a single-row table.

    Checkpoints with ``type_vocab_size == 1`` (bge-m3, bge-reranker-v2-m3,
    granite-embedding-125m/278m) carry a one-row ``token_type_embeddings``
    table, so every index is 0 and the gather is really a broadcast-add of that
    single row. Emitting it as a gather makes the Spyre Inductor backend lower
    it as a Pointwise op whose two inputs demand incompatible stick layouts —
    the ids stick along the sequence dim (int32) and the weight along hidden
    (fp16), and the one output cannot satisfy both.

    Indexing the row directly keeps it a plain broadcast and is numerically
    identical. The row is not necessarily zero (bge-reranker-v2-m3's has absmax
    0.205), so it cannot simply be skipped.
    """
    table = emb.token_type_embeddings
    if token_type_ids is None or table.num_embeddings == 1:
        return h + table.weight[0]
    return h + table(token_type_ids)


def encoder_backbone_forward(model, input_ids, attn_mask, position_ids, token_type_ids):
    """Encoder backbone forward: embedding table + LN + compiled encoder blocks.

    Used by BERT-style (no RoPE, no KV cache) encoder-only models. Counterpart
    of ``standard_gqa_backbone_forward`` for decoder models.

    Args:
        model: Prepared BertModel (or equivalent) on Spyre. Must have
            ``model._spyre_compiled_blocks`` set by ``prepare_for_spyre``.
        input_ids: ``[B, padded_len]`` token ids.
        attn_mask: ``[B, 1, padded_len, padded_len]`` additive fp16 mask built
            with ``is_causal=False`` (zeros for real-token pairs, -inf elsewhere).
        position_ids: ``[B, padded_len]`` position indices (0..actual_len-1 for
            real tokens, 0 for pad slots).
        token_type_ids: ``[B, padded_len]`` long tensor (all zeros for
            single-sentence embedding workloads).

    Returns:
        ``last_hidden_state`` ``[B, padded_len, H]``.

    Note: ``nn.LayerNorm`` runs as-is inside the compiled block on CPU. On
    Spyre the compiler should lower it via the ``spyre::layer_norm`` op; if not,
    a per-instance wrapper will be needed in a follow-up.
    """
    backbone = get_backbone(model)
    emb = backbone.embeddings
    h = emb.word_embeddings(input_ids) + emb.position_embeddings(position_ids)
    h = add_token_type_embedding(h, emb, token_type_ids)
    h = emb.LayerNorm(h)
    # Spyre layout workaround: BERT post-LN ends each block on a broadcast
    # against a 1D weight/bias. Spyre tensors produced this way read
    # correctly via ``.to("cpu")`` but are mis-read by subsequent on-device
    # ops, so the next compiled block's matmul sees garbage. ``.clone()``
    # in eager Python (outside torch.compile) allocates a fresh
    # canonical-layout tensor and copies through, fixing the handoff.
    h = h.clone() if h.device.type == "spyre" else h
    for compiled_block in model._spyre_compiled_blocks:
        h = compiled_block(h, attn_mask)
        if h.device.type == "spyre":
            h = h.clone()
    return h


def rope_padded_head_dim(cfg) -> int | None:
    """Head dim ``prepare_rope_and_heads`` pads attention to, or ``None`` if it won't.

    The RoPE reshape ``[B, L, H, 2, D/2]`` requires ``D/2 >= BLOCK_SIZE``, so the
    head dim is rounded up to the next multiple of ``2 * BLOCK_SIZE``.
    """
    orig_head_dim = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    stick_aligned_head_dim = (
        (orig_head_dim + 2 * BLOCK_SIZE - 1) // (2 * BLOCK_SIZE)
    ) * (2 * BLOCK_SIZE)
    return stick_aligned_head_dim if stick_aligned_head_dim > orig_head_dim else None


_PADDED_ATTENTION_PROJECTIONS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})


def padded_attention_stays_on_host(model, target_name) -> bool:
    """Direct-load host rule for adapters whose prep runs ``pad_attention_heads``.

    ``pad_attention_heads`` rebuilds ``self_attn.{q,k,v,o}_proj`` on the host.
    A projection already on the device is first read back with
    ``proj.to("cpu")``, which is lossy for fp16 (DLFLOAT16 on the device), and
    the padded result is then transferred a second time by the final model move.
    Keeping these weights on the host avoids both. Adapters that call
    ``prepare_rope_and_heads`` expose this as ``spyre_direct_stays_on_host``.
    """
    if rope_padded_head_dim(text_config(model.config)) is None:
        return False
    parts = target_name.split(".")
    try:
        attn_at = parts.index("self_attn")
    except ValueError:
        return False
    return (
        attn_at + 1 < len(parts) and parts[attn_at + 1] in _PADDED_ATTENTION_PROJECTIONS
    )


def prepare_rope_and_heads(model):
    cfg = text_config(model.config)
    orig_head_dim = (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    )
    local_query_heads = _local_query_head_count(model, orig_head_dim)
    local_kv_heads = {shape[0] for shape in kv_cache_shapes(model)}
    incompatible_kv_heads = sorted(
        num_kv_heads
        for num_kv_heads in local_kv_heads
        if num_kv_heads <= 0 or local_query_heads % num_kv_heads != 0
    )
    if incompatible_kv_heads:
        raise ValueError(
            "local query heads must be divisible by every local KV-head count, "
            f"got query_heads={local_query_heads}, "
            f"kv_heads={incompatible_kv_heads}"
        )
    model._spyre_decode_mask_num_heads = local_query_heads

    padded_head_dim = rope_padded_head_dim(cfg)
    if padded_head_dim is not None:
        pad_attention_heads(
            model,
            get_backbone(model).layers,
            orig_head_dim,
            padded_head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        )

    model._spyre_rope = PrecomputedRotaryEmbedding(
        get_backbone(model).rotary_emb,
        padded_head_dim=padded_head_dim,
    )


def prepare_standard_gqa(model, *, runtime=None):
    """Apply Spyre adaptations for standard GQA models in-place.

    Args:
        model: HF model (on CPU, eval mode, requires_grad=False).
    """
    prepare_rope_and_heads(model)
    if runtime is None:
        prepare_lm_head_for_spyre(model)
    backbone = get_backbone(model)
    model._spyre_compiled_blocks = prepare_standard_gqa_blocks(
        backbone.layers, runtime=runtime
    )
    model._spyre_compiled_norm = compile_block(backbone.norm, runtime)


# ---------------------------------------------------------------------------
# Embedding-path prefill driver
# ---------------------------------------------------------------------------


def prefill_embed(
    run_backbone_forward_fn: Callable[..., torch.Tensor],
    model: PreTrainedModel,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    *,
    inputs_embeds: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    is_causal: bool | None = None,
) -> torch.Tensor:
    """Run an embedding backbone with block padding and throwaway KV caches.

    Accept token IDs or preassembled embeddings, including a multimodal HF
    frontend's soft tokens. Auxiliary tensors are built on CPU; only completed
    backbone inputs move to DEVICE. Preserve explicit positions and arbitrary
    tokenizer padding. Existing callers retain causal attention by default.
    """
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    inputs: torch.Tensor
    if input_ids is not None:
        inputs = input_ids
    else:
        assert inputs_embeds is not None
        inputs = inputs_embeds
    batch_size, seq_len = inputs.shape[:2]
    if batch_size == 0 or seq_len == 0:
        raise ValueError(
            "Embedding inputs must contain at least one sequence and token"
        )
    if attention_mask is None:
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, seq_len):
        raise ValueError("attention_mask must match the input [batch, sequence] shape")
    attention_mask = attention_mask.to("cpu", dtype=torch.bool)
    if not attention_mask.any(dim=1).all():
        raise ValueError("Every input row must contain at least one unmasked token")
    if is_causal is None:
        is_causal = getattr(model.config, "is_causal", True) and not getattr(
            model.config, "use_bidirectional_attention", False
        )
    pad_amount: int = (-seq_len) % BLOCK_SIZE
    padded_len: int = seq_len + pad_amount
    if input_ids is not None:
        input_ids = F.pad(input_ids.to("cpu"), (0, pad_amount), value=0)
    if inputs_embeds is not None:
        inputs_embeds = F.pad(inputs_embeds.to("cpu"), (0, 0, 0, pad_amount))
    if position_ids is None:
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1).clone()
        if is_causal:
            # Retain the existing decoder embedding driver's padded positions.
            position_ids.masked_fill_(~attention_mask, 0)
    position_ids = F.pad(position_ids.to("cpu"), (0, pad_amount))
    valid: torch.Tensor = F.pad(attention_mask, (0, pad_amount), value=False)
    dtype: torch.dtype = get_model_dtype(model)
    mask = torch.zeros(batch_size, 1, padded_len, padded_len, dtype=dtype)
    mask.masked_fill_(~valid[:, None, None, :], -torch.inf)
    if is_causal:
        future = torch.ones(padded_len, padded_len, dtype=torch.bool).triu(1)
        mask.masked_fill_(future[None, None], -torch.inf)
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    keys, values = allocate_kv_caches(
        model, batch_size, padded_len, dtype, device=DEVICE
    )
    embed_kwargs: dict[str, torch.Tensor] = (
        {"inputs_embeds": inputs_embeds.to(DEVICE)} if inputs_embeds is not None else {}
    )
    hidden: torch.Tensor = run_backbone_forward_fn(
        model,
        input_ids.to(DEVICE) if input_ids is not None else None,
        position_ids.to(DEVICE),
        mask.to(DEVICE),
        keys,
        values,
        cache_index=make_cache_index(0, padded_len, DEVICE),
        **embed_kwargs,
    )
    return hidden[:, :seq_len]


@can_return_tuple
def prefill_embed_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    output_hidden_states: bool | int | list[int] | None = None,
    output_attentions: bool | None = None,
    *,
    run_backbone_forward_fn: Callable[..., torch.Tensor],
    is_causal: bool | None = None,
    **kwargs: Any,
) -> BaseModelOutput:
    """Expose a prefill backbone as an HF forward, sharing public output handling.

    Backbones that support hidden-state output accept a ``hidden_states`` list
    and append the embedding and each block's output. HF's selection utilities
    retain the same indices and None placeholders as its output capturer.
    """
    del kwargs
    if output_attentions is None:
        output_attentions = getattr(model.config, "output_attentions", False)
    if output_attentions:
        raise SpyreUnsupportedFeatureError(
            "Compiled embedding blocks do not return attention weights"
        )
    if output_hidden_states is None:
        output_hidden_states = getattr(model.config, "output_hidden_states", False)
    captured: list[torch.Tensor] | None = [] if output_hidden_states else None
    run: Callable[..., torch.Tensor] = (
        functools.partial(run_backbone_forward_fn, hidden_states=captured)
        if captured is not None
        else run_backbone_forward_fn
    )
    hidden: torch.Tensor = prefill_embed(
        run,
        model,
        input_ids,
        attention_mask,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        is_causal=is_causal,
    ).to("cpu")
    states: tuple[torch.Tensor | None, ...] | None = None
    if captured is not None:
        if getattr(model.config, "tie_last_hidden_states", None) is not False:
            captured[-1] = hidden
        indices: list[int] | None = selected_hidden_states(output_hidden_states)
        selected: set[int] | None = (
            resolve_hidden_states_indices(
                model, indices, num_hidden_states=len(captured)
            )
            if indices is not None
            else None
        )
        states = tuple(
            (
                value[:, : hidden.shape[1]].to("cpu")
                if selected is None or index in selected
                else None
            )
            for index, value in enumerate(captured)
        )
    output = BaseModelOutput(last_hidden_state=hidden)
    if states is not None:
        # HF's capture_outputs uses this mapping interface too: its selected
        # hidden-state tuples can contain None despite the field annotation.
        output["hidden_states"] = states
    return output


# ---------------------------------------------------------------------------
# Encoder-only prefill driver (BERT-family)
# ---------------------------------------------------------------------------


def prefill_encoder(
    run_encoder_forward_fn: Callable,
    model,
    input_ids,
    attention_mask,
    token_type_ids=None,
):
    """One-shot prefill for encoder-only (BERT-style) embedding models.

    Counterpart of ``prefill_embed`` for models with no KV cache and no RoPE:
    ``prefill_embed`` reads ``num_key_value_heads`` and allocates KV caches,
    which encoder configs like ``BertConfig`` do not provide.

    Device split: same as ``prefill_embed``. The auxiliary tensors
    (padding, ``position_ids``, ``token_type_ids``, ``attn_mask``) are built on
    **CPU**, then moved to Spyre right before the backbone call. Only the
    backbone matmuls run on Spyre; the returned hidden state is on Spyre.

    Args:
        run_encoder_forward_fn: ``fn(model, input_ids, attn_mask, position_ids,
            token_type_ids) -> [B, padded_len, H]``. Pass the adapter's
            ``_run_backbone_forward`` (i.e. ``encoder_backbone_forward``).
        model: Prepared encoder backbone on Spyre (loaded via ``AutoModel``).
        input_ids: ``[B, L]`` token ids on CPU. Right-padded by the tokenizer.
        attention_mask: ``[B, L]`` mask on CPU; 1 for real tokens, 0 for pad.
        token_type_ids: Optional ``[B, L]`` on CPU. Defaults to all-zeros when
            None (correct for single-sentence embedding workloads).

    Returns:
        ``last_hidden_state``: ``[B, L, H]`` on Spyre, cropped back to the input
        ``L``. Caller moves to CPU as needed.
    """
    if input_ids.ndim != 2:
        raise ValueError(
            f"input_ids must have shape [batch, sequence], got {input_ids.shape}"
        )
    if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError(
            "attention_mask must have the same [batch, sequence] shape as input_ids"
        )
    if input_ids.shape[1] == 0:
        raise ValueError("Encoder inputs must contain at least one token")
    if token_type_ids is not None and token_type_ids.shape != input_ids.shape:
        raise ValueError(
            "token_type_ids must have the same [batch, sequence] shape as input_ids"
        )

    # HF pipelines may place inputs on ``model.device`` (Spyre). Padding and
    # position construction happen on CPU; only completed graph inputs move to
    # Spyre below.
    input_ids = input_ids.to("cpu")
    attention_mask = attention_mask.to("cpu")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to("cpu")

    # ``actual_lengths`` and position construction below assume right padding.
    if torch.any(attention_mask[:, 1:] > attention_mask[:, :-1]):
        raise ValueError("Encoder task inputs must be right-padded")

    bsz, seq_len = input_ids.shape

    # Pad to BLOCK_SIZE multiple on the right
    padded_len = math.ceil(seq_len / BLOCK_SIZE) * BLOCK_SIZE
    pad_amount = padded_len - seq_len
    if pad_amount > 0:
        input_ids = F.pad(input_ids, (0, pad_amount), value=0)

    # Per-sequence real-token count
    actual_lengths = attention_mask.sum(dim=1)  # [B]

    # Position ids: 0..actual_len-1 for real tokens, 0 for pads
    position_ids = torch.zeros((bsz, padded_len), dtype=torch.long)
    for b in range(bsz):
        actual = actual_lengths[b].item()
        position_ids[b, :actual] = torch.arange(actual)

    # Token type ids: zero tensor if not provided
    if token_type_ids is None:
        tt_ids = torch.zeros((bsz, padded_len), dtype=torch.long)
    else:
        tt_pad = padded_len - token_type_ids.shape[1]
        tt_ids = (
            F.pad(token_type_ids, (0, tt_pad), value=0)
            if tt_pad > 0
            else token_type_ids
        )

    # Bidirectional mask: real tokens attend to all other real tokens. Match the
    # model dtype because SDPA requires a floating-point mask to match q/k/v.
    mask = build_prefill_mask_right_padded(
        bsz,
        padded_len,
        actual_lengths,
        is_causal=False,
        dtype=get_model_dtype(model),
    )

    h = run_encoder_forward_fn(
        model,
        input_ids.to(device=DEVICE, dtype=torch.int32),
        mask.to(DEVICE),
        position_ids.to(DEVICE),
        tt_ids.to(DEVICE),
    )

    # Crop the block-pad back off. h is on Spyre here.
    h = h[:, :seq_len, :]

    return h


def prefill_masked_lm(
    run_encoder_forward_fn: Callable,
    model,
    input_ids,
    attention_mask,
    token_type_ids=None,
) -> torch.Tensor:
    """Run an encoder on Spyre and its masked-LM head on CPU."""
    last_hidden_state = prefill_encoder(
        run_encoder_forward_fn,
        model,
        input_ids,
        attention_mask,
        token_type_ids=token_type_ids,
    )

    if hasattr(model, "cls"):
        head = model.cls
        head_device = next(head.parameters()).device
        logits: torch.Tensor = head(last_hidden_state.to(head_device))
    elif hasattr(model, "head") and hasattr(model, "decoder"):
        head_device = next(model.head.parameters()).device
        hidden = model.head(last_hidden_state.to(head_device))
        logits = model.decoder(hidden)
    elif hasattr(model, "lm_head"):
        head = model.lm_head
        head_device = next(head.parameters()).device
        logits = head(last_hidden_state.to(head_device))
    elif hasattr(model, "vocab_transform") and hasattr(model, "vocab_projector"):
        # DistilBERT-style head: vocab_transform -> activation -> vocab_layer_norm
        # -> vocab_projector.  All three submodules are kept on CPU.
        head_device = next(model.vocab_transform.parameters()).device
        hidden = last_hidden_state.to(head_device)
        hidden = model.vocab_transform(hidden)
        if hasattr(model, "activation"):
            hidden = model.activation(hidden)
        if hasattr(model, "vocab_layer_norm"):
            hidden = model.vocab_layer_norm(hidden)
        logits = model.vocab_projector(hidden)
    else:
        raise SpyreUnsupportedModelError(
            f"Unsupported masked-LM head layout for {type(model).__name__}"
        )

    return logits.to("cpu")


def prefill_question_answering(
    run_encoder_forward_fn: Callable,
    model,
    input_ids,
    attention_mask,
    token_type_ids=None,
) -> tuple[torch.FloatTensor, torch.FloatTensor]:
    """Run an encoder and its extractive-QA head on Spyre."""
    last_hidden_state = prefill_encoder(
        run_encoder_forward_fn,
        model,
        input_ids,
        attention_mask,
        token_type_ids=token_type_ids,
    )

    qa_outputs = model.qa_outputs
    head_device = next(qa_outputs.parameters()).device
    logits = qa_outputs(last_hidden_state.to(head_device))
    if logits.shape[-1] != 2:
        raise SpyreUnsupportedModelError(
            f"Extractive question answering requires num_labels=2, got {logits.shape[-1]}"
        )
    start_logits, end_logits = logits.unbind(dim=-1)
    return start_logits.to("cpu"), end_logits.to("cpu")


# ---------------------------------------------------------------------------
# Sequence-classification prefill driver
# ---------------------------------------------------------------------------


def prefill_sequence_classification(
    run_encoder_forward_fn: Callable,
    model,
    input_ids,
    attention_mask,
    token_type_ids=None,
) -> torch.Tensor:
    """Run an encoder and its sequence-classification head on Spyre."""
    last_hidden_state = prefill_encoder(
        run_encoder_forward_fn,
        model,
        input_ids,
        attention_mask,
        token_type_ids=token_type_ids,
    )

    classifier = model.classifier
    cls_device = next(classifier.parameters()).device
    logits: torch.Tensor = classifier(last_hidden_state.to(cls_device))
    return logits.to("cpu")


# ---------------------------------------------------------------------------
# Token-classification prefill driver (NER / POS / chunking families)
# ---------------------------------------------------------------------------


def prefill_token_classification(
    run_encoder_forward_fn: Callable,
    model,
    input_ids,
    attention_mask,
    token_type_ids=None,
) -> torch.Tensor:
    """Run an encoder and its token-classification head on Spyre.

    Drives the encoder backbone via ``prefill_encoder``, then applies
    ``model.classifier`` (a single linear layer whose output dim equals
    ``config.num_labels``) to every token position on device, so only the
    ``[B, L, num_labels]`` logits are copied to CPU.

    Args:
        run_encoder_forward_fn: ``fn(model, input_ids, attn_mask, position_ids,
            token_type_ids) -> [B, padded_len, H]``.
        model: Prepared ``BertForTokenClassification`` (or compatible) on Spyre.
        input_ids: ``[B, L]`` token ids on CPU. Right-padded by the tokenizer.
        attention_mask: ``[B, L]`` mask on CPU; 1 for real tokens, 0 for pad.
        token_type_ids: Optional ``[B, L]`` on CPU. Defaults to all-zeros when
            None.

    Returns:
        ``logits``: ``[B, L, num_labels]`` float32 tensor on CPU.
    """
    last_hidden_state = prefill_encoder(
        run_encoder_forward_fn,
        model,
        input_ids,
        attention_mask,
        token_type_ids=token_type_ids,
    )

    classifier = model.classifier
    head_device = next(classifier.parameters()).device
    logits: torch.Tensor = classifier(last_hidden_state.to(head_device))
    return logits.to("cpu")


# ---------------------------------------------------------------------------
# Pre-LN encoder preparation (CLIP / SigLIP text and vision towers)
# ---------------------------------------------------------------------------
#
# Shared by hf_clip, hf_siglip and hf_siglip_vision. Despite the
# make_vision_encoder_block name, these prepare text towers too: the
# requirement is the pre-LN layer layout, not the modality.


CompiledBlock = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


def prepare_pre_ln_encoder(
    encoder: Any, config: PretrainedConfig
) -> tuple[list[CompiledBlock], int]:
    """Pad heads/MLPs and compile pre-LN blocks with the original SDPA scale.

    Callers must pass pre-LN layers (``h += attn(ln1(h)); h += mlp(ln2(h))``)
    exposing ``self_attn.{q,k,v,out}_proj``, ``layer_norm1``, ``layer_norm2``
    and ``mlp.{fc1,activation_fn,fc2}``; the layout is not checked here.
    """
    num_heads = config.num_attention_heads
    original_head_dim: int = getattr(config, "head_dim", None) or (
        config.hidden_size // num_heads
    )
    head_dim = ((original_head_dim + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    layers: list[Any] = list(encoder.layers)

    if head_dim > original_head_dim:
        pad_attention_heads_linear(
            encoder,
            (layer.self_attn for layer in layers),
            original_head_dim,
            head_dim,
            num_heads,
        )
    intermediate_size = config.intermediate_size
    padded_intermediate = (
        (intermediate_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    ) * BLOCK_SIZE
    if padded_intermediate > intermediate_size:
        pad_encoder_mlp(layers, intermediate_size, padded_intermediate)

    blocks: list[CompiledBlock] = [
        make_vision_encoder_block(
            q_proj=layer.self_attn.q_proj,
            k_proj=layer.self_attn.k_proj,
            v_proj=layer.self_attn.v_proj,
            o_proj=layer.self_attn.out_proj,
            layer_norm1=layer.layer_norm1,
            layer_norm2=layer.layer_norm2,
            ffn_in=layer.mlp.fc1,
            act=layer.mlp.activation_fn,
            ffn_out=layer.mlp.fc2,
            num_heads=num_heads,
            head_dim=head_dim,
            scale=original_head_dim**-0.5,
        )
        for layer in layers
    ]
    return blocks, head_dim


def patch_pre_ln_encoder_forward(
    encoder: nn.Module, blocks: list[CompiledBlock]
) -> None:
    """Install a padded block loop, retaining HF's explicit/implicit causal mask."""

    def encoder_forward(
        self: nn.Module,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        if kwargs.get("output_attentions", False):
            raise ValueError("Spyre encoder blocks do not return attention weights")
        if kwargs.get("output_hidden_states", False):
            raise ValueError(
                "Spyre encoder blocks do not return intermediate hidden states"
            )
        seq_len = inputs_embeds.shape[1]
        mask = attention_mask.cpu() if attention_mask is not None else None
        # HF's SDPA path can omit a causal text mask and rely on is_causal.
        # The compiled block uses is_causal=False, so materialize it here.
        if mask is None and kwargs.get("is_causal", False):
            mask = torch.ones((seq_len, seq_len), dtype=torch.bool).tril()[None, None]
        hidden = inputs_embeds.to(DEVICE)
        pad_len = (-seq_len) % BLOCK_SIZE
        if pad_len:
            hidden = F.pad(hidden, (0, 0, 0, pad_len))
            if mask is None:
                mask = torch.ones((1, 1, 1, seq_len), dtype=torch.bool)
            # Added queries may attend to real keys, avoiding all-masked rows.
            # Added keys must remain inaccessible to every query.
            if mask.shape[-2] == seq_len:
                allowed: bool | float = True if mask.dtype == torch.bool else 0.0
                mask = F.pad(mask, (0, 0, 0, pad_len), value=allowed)
            blocked: bool | float = False if mask.dtype == torch.bool else float("-inf")
            mask = F.pad(mask, (0, pad_len), value=blocked)
        if mask is not None:
            mask = mask.to(DEVICE)
        hidden = to_batch_outer_layout(hidden, copy=True)
        compiled_blocks: list[CompiledBlock] = getattr(self, "_spyre_compiled_blocks")
        for block in compiled_blocks:
            hidden = block(hidden, mask)
            if hidden.device.type == "spyre":
                hidden = to_batch_outer_layout(hidden, copy=True)
        # Crop on CPU, where HF also performs pooling and final normalization.
        output = BaseModelOutput()
        output["last_hidden_state"] = hidden.cpu()[:, :seq_len]
        return output

    setattr(encoder, "_spyre_compiled_blocks", blocks)
    bind_method(encoder, "forward", encoder_forward)


def patch_cpu_inputs(
    module: torch.nn.Module,
    input_names: tuple[str, ...] | None = None,
    *,
    method_name: str = "forward",
) -> None:
    """Keep tensor inputs on CPU before HF embeddings/mask construction.

    If names are provided, they follow the selected method's positional argument
    order and restrict which tensors move. Otherwise, move every direct tensor
    argument. Non-tensor arguments, including output flags, pass through unchanged.
    """
    original_forward: Callable[..., Any] = weak_method(module, method_name)

    @functools.wraps(getattr(type(module), method_name))
    def forward(self: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        cpu_args: tuple[Any, ...] = tuple(
            (
                value.cpu()
                if (input_names is None or index < len(input_names))
                and isinstance(value, torch.Tensor)
                else value
            )
            for index, value in enumerate(args)
        )
        cpu_kwargs: dict[str, Any] = {
            name: (
                value.cpu()
                if (input_names is None or name in input_names)
                and isinstance(value, torch.Tensor)
                else value
            )
            for name, value in kwargs.items()
        }
        return original_forward(*cpu_args, **cpu_kwargs)

    bind_method(module, method_name, forward)


# ---------------------------------------------------------------------------
# Vision-encoder prefill driver
# ---------------------------------------------------------------------------


def vision_backbone_forward(model, patch_embeds, output_hidden_states=False):
    """Vision-tower backbone forward: compiled pre-LN blocks + post-LN.

    The patch embedding (Conv2d + position-embedding add) is done *before* this
    call by ``prefill_vision`` — it produces ``patch_embeds`` ``[B, P, H]``,
    which this function feeds through the compiled encoder blocks and the
    tower's final LayerNorm.

    Mirrors ``encoder_backbone_forward``'s Spyre layout workaround: a pre-LN /
    LayerNorm-terminated block can leave a Spyre tensor in a layout the next
    block's matmul mis-reads, so we ``.clone()`` between on-device blocks to
    force a canonical-layout copy. With more than one crop or image that copy
    is ``to_batch_outer_layout``, so each crop stays contiguous.

    Args:
        model: prepared vision tower; must have ``model._spyre_compiled_blocks``
            and ``model._spyre_post_layernorm`` set by ``prepare_for_spyre``.
        patch_embeds: ``[B, P, H]`` patch sequence (already on DEVICE).
        output_hidden_states: when True, also return the per-layer hidden states
            (HF convention: ``[patch_embeds, out_layer0, ..., out_layerN-1]`` —
            N+1 entries, NOT post-LN'd). VLMs select an intermediate layer
            (e.g. ``vision_feature_layer=-2``) from this tuple.

    Returns:
        ``last_hidden_state`` ``[B, P, H]`` (post-LN), or
        ``(last_hidden_state, hidden_states_tuple)`` when ``output_hidden_states``.
    """
    h = patch_embeds
    h = to_batch_outer_layout(h, copy=True) if h.device.type == "spyre" else h
    hidden_states = [h] if output_hidden_states else None
    for compiled_block in model._spyre_compiled_blocks:
        h = compiled_block(h)
        if h.device.type == "spyre":
            h = to_batch_outer_layout(h, copy=True)
        if output_hidden_states:
            hidden_states.append(h)
    h = model._spyre_post_layernorm(h)
    if h.device.type == "spyre":
        h = h.clone()
    if output_hidden_states:
        return h, tuple(hidden_states)
    return h


def prefill_vision(
    run_vision_forward_fn: Callable[
        ..., torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]
    ],
    model: Any,
    pixel_values: torch.Tensor,
    output_hidden_states: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """One-shot vision-tower prefill: pixels -> patch-sequence hidden states.

    The vision tower has no padding, no attention mask, and a fixed patch count
    (``(image_size / patch_size) ** 2``), so this is simpler than
    ``prefill_encoder``: the patch sequence is already a clean BLOCK_SIZE
    multiple (e.g. SigLIP 384/16 → 24² = 576 = 9·64) and every patch is real.

    The adapter's patch embedding runs on the tower's device, using native
    Conv2d and learned position addition. The result is passed to the compiled
    backbone on DEVICE.

    Args:
        run_vision_forward_fn: ``fn(model, patch_embeds) -> [B, P, H]`` — pass
            the adapter's ``_run_backbone_forward`` (``vision_backbone_forward``).
        model: prepared vision tower. Must expose ``model._spyre_patch_embed``
            (callable pixels -> ``[B, P, H]``, set by ``prepare_for_spyre``).
        pixel_values: ``[B, C, image_size, image_size]`` (e.g. ``[B, 3, 384, 384]``).
            A multi-tile ``[B, T, C, H, W]`` input must be flattened to
            ``[B*T, C, H, W]`` by the caller.

    Returns:
        ``last_hidden_state`` ``[B, P, H]``, or
        ``(last_hidden_state, hidden_states_tuple)`` when ``output_hidden_states``.
    """
    patch_embeds: torch.Tensor = model._spyre_patch_embed(pixel_values)  # [B, P, H]
    return run_vision_forward_fn(
        model, patch_embeds.to(DEVICE), output_hidden_states=output_hidden_states
    )
