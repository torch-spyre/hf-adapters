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

"""FP8 checkpoint support: detect the scheme, then dequantize or keep it in FP8.

FP8 checkpoints store each weight as a 1-byte float plus a scale shared by a
tensor, an output row, or a 128x128 block (``real ≈ fp8 * scale``). Matrix
multiplications always run in bf16; ``fp8_mode`` picks how the weights are held:

- ``"dequantize"`` (default): Transformers multiplies the scales back in while
  loading and the adapter sees an ordinary bf16/fp16 model. Memory and speed are
  the same as the unquantized checkpoint.
- ``"weight_only"``: after loading, each eligible ``nn.Linear`` becomes a
  ``SpyreFP8Linear`` that keeps the FP8 bytes and fp16 scales on the card and
  converts them to bf16 inside the compiled forward (less resident memory).

See ``docs/fp8.md`` for formats, coverage and measurements.

Two Hub formats are supported:

- ``quant_method="fp8"`` — Transformers' FineGrainedFP8 (e.g.
  ``Qwen/Qwen3-0.6B-FP8``, Ministral-3): e4m3/e5m2 weights, ``weight_scale_inv``
  per block.
- ``quant_method="compressed-tensors"`` with float-8 weights in every config
  group (e.g. RedHatAI ``*-FP8`` / ``*-FP8-dynamic``): per-tensor or per-channel
  ``weight_scale``. Needs the ``compressed-tensors`` package
  (``pip install 'hf-adapters-spyre[fp8]'``).

Transformers already falls back to dequantizing FineGrainedFP8 when no GPU is
present, but compressed-tensors defaults to keeping weights compressed and
decompressing them inside ``forward`` — which compiled Spyre blocks cannot
trace. ``fp8_load_kwargs`` therefore always requests dequantization explicitly,
independent of what hardware the host has.

Other quantization methods (GPTQ, AWQ, bitsandbytes, fbgemm FP8, NVFP4, INT
compressed-tensors schemes, ...) need GPU kernels and are rejected up front
with ``SpyreUnsupportedModelError`` instead of failing deep inside Transformers.
"""

from __future__ import annotations

import gc
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from hf_adapters.hf_common import SpyreUnsupportedModelError

FP8_METHOD_FINEGRAINED = "fp8"
FP8_METHOD_COMPRESSED_TENSORS = "compressed-tensors"
SUPPORTED_FP8_METHODS = frozenset(
    {FP8_METHOD_FINEGRAINED, FP8_METHOD_COMPRESSED_TENSORS}
)

Granularity = Literal["tensor", "channel", "block"]


@dataclass(frozen=True)
class FP8Scheme:
    """Description of an FP8 checkpoint's quantization layout.

    Attributes:
        method: ``"fp8"`` or ``"compressed-tensors"``.
        fmt: FP8 encoding of the stored weights, ``"e4m3"`` or ``"e5m2"``.
        granularity: What one weight scale covers — the whole tensor, one
            output row (``"channel"``), or a ``block_size`` tile.
        block_size: ``(rows, cols)`` of a scale block, for ``"block"`` only.
        activation: ``"dynamic"``, ``"static"`` or ``"none"`` (weight-only).
            Informational while weights are dequantized on load.
        ignore: Modules the checkpoint keeps in high precision (e.g. ``lm_head``).
    """

    method: str
    fmt: str
    granularity: Granularity
    block_size: tuple[int, int] | None
    activation: str
    ignore: tuple[str, ...]


def quantization_config_dict(config: PretrainedConfig | None) -> dict[str, Any] | None:
    """Return the checkpoint's ``quantization_config`` as a dict, or ``None``.

    Multimodal wrappers keep it on the top-level config; a nested
    ``text_config`` is checked as a fallback.
    """
    if config is None:
        return None
    for cfg in (config, getattr(config, "text_config", None)):
        qc = getattr(cfg, "quantization_config", None)
        if qc is None:
            continue
        if isinstance(qc, dict):
            return qc
        to_dict = getattr(qc, "to_dict", None)
        if callable(to_dict):
            as_dict = to_dict()
            if isinstance(as_dict, dict):
                return as_dict
    return None


def _unsupported(method: str, reason: str) -> SpyreUnsupportedModelError:
    return SpyreUnsupportedModelError(
        f"Quantized checkpoint (quant_method={method!r}) is not supported on "
        f"Spyre: {reason}. Supported: FP8 checkpoints with quant_method 'fp8' "
        "or 'compressed-tensors' (float 8-bit weights), or an unquantized "
        "checkpoint."
    )


def _finegrained_scheme(qc: dict[str, Any]) -> FP8Scheme:
    fmt = str(qc.get("fmt", "e4m3"))
    if fmt not in ("e4m3", "e5m2"):
        raise _unsupported(FP8_METHOD_FINEGRAINED, f"unknown FP8 format fmt={fmt!r}")
    block = qc.get("weight_block_size")
    block_size = (int(block[0]), int(block[1])) if block else None
    return FP8Scheme(
        method=FP8_METHOD_FINEGRAINED,
        fmt=fmt,
        granularity="block" if block_size else "tensor",
        block_size=block_size,
        activation=str(qc.get("activation_scheme", "dynamic")),
        ignore=tuple(qc.get("modules_to_not_convert") or ()),
    )


def _compressed_tensors_scheme(qc: dict[str, Any]) -> FP8Scheme:
    method = FP8_METHOD_COMPRESSED_TENSORS
    groups = qc.get("config_groups") or {}
    if not groups:
        raise _unsupported(method, "no config_groups in quantization_config")

    granularities: set[str] = set()
    block_sizes: set[tuple[int, int]] = set()
    activations: set[str] = set()
    for name, group in groups.items():
        weights = group.get("weights") or {}
        if weights.get("type") != "float" or int(weights.get("num_bits", 0)) != 8:
            raise _unsupported(
                method,
                f"config group {name!r} quantizes weights to "
                f"{weights.get('type')}{weights.get('num_bits')}, only float8 "
                "weights can be dequantized for Spyre",
            )
        strategy = str(weights.get("strategy", "tensor"))
        if strategy not in ("tensor", "channel", "block"):
            raise _unsupported(method, f"weight strategy {strategy!r}")
        granularities.add(strategy)
        if strategy == "block":
            block = weights.get("block_structure")
            if block:
                block_sizes.add((int(block[0]), int(block[1])))

        acts = group.get("input_activations")
        if not acts:
            activations.add("none")
        else:
            activations.add("dynamic" if acts.get("dynamic") else "static")

    if len(granularities) != 1 or len(activations) != 1 or len(block_sizes) > 1:
        # Mixed schemes still dequantize fine; report the coarsest description.
        granularity: Granularity = "tensor"
    else:
        only = granularities.pop()
        granularity = (
            "block" if only == "block" else "channel" if only == "channel" else "tensor"
        )

    return FP8Scheme(
        method=method,
        fmt="e4m3",  # compressed-tensors float8 is always float8_e4m3fn
        granularity=granularity,
        block_size=block_sizes.pop() if len(block_sizes) == 1 else None,
        activation=activations.pop() if len(activations) == 1 else "mixed",
        ignore=tuple(qc.get("ignore") or ()),
    )


# Quantization methods that Transformers itself dequantizes to bf16 on a host
# without GPU kernels (e.g. openai/gpt-oss MXFP4 experts). They load exactly as
# they did before FP8 support: no FP8 kwargs, no ``weight_only`` conversion.
HF_DEQUANTIZED_METHODS = frozenset({"mxfp4"})


def detect_fp8_scheme(config: PretrainedConfig | None) -> FP8Scheme | None:
    """Describe the checkpoint's FP8 scheme.

    Returns:
        ``None`` for an unquantized checkpoint or one quantized with a method in
        ``HF_DEQUANTIZED_METHODS``, otherwise its ``FP8Scheme``.

    Raises:
        SpyreUnsupportedModelError: The checkpoint is quantized with a method
            (or a compressed-tensors scheme) that cannot run on Spyre.
    """
    qc = quantization_config_dict(config)
    if qc is None:
        return None
    method = str(qc.get("quant_method", "")).lower()
    if method in HF_DEQUANTIZED_METHODS:
        return None
    if method == FP8_METHOD_FINEGRAINED:
        return _finegrained_scheme(qc)
    if method == FP8_METHOD_COMPRESSED_TENSORS:
        return _compressed_tensors_scheme(qc)
    if method == "fbgemm_fp8":
        raise _unsupported(
            method, "fbgemm FP8 has no CPU dequantization path in Transformers"
        )
    raise _unsupported(method or "<missing>", "it needs GPU kernels")


def fp8_load_kwargs(config: PretrainedConfig | None) -> dict[str, Any]:
    """``from_pretrained`` kwargs that dequantize an FP8 checkpoint on load.

    Returns ``{}`` for an unquantized checkpoint. For FP8 checkpoints the
    checkpoint's own config is rebuilt with ``dequantize=True`` — rebuilt rather
    than a fresh ``FineGrainedFP8Config(dequantize=True)``, whose loading
    attributes would also overwrite the checkpoint's ``modules_to_not_convert``.

    Raises:
        SpyreUnsupportedModelError: See ``detect_fp8_scheme``.
        ImportError: A compressed-tensors checkpoint without the
            ``compressed-tensors`` package installed.
    """
    scheme = detect_fp8_scheme(config)
    if scheme is None:
        return {}
    qc = quantization_config_dict(config)
    assert qc is not None  # detect_fp8_scheme returned a scheme

    if scheme.method == FP8_METHOD_FINEGRAINED:
        from transformers import FineGrainedFP8Config

        fp8_config = FineGrainedFP8Config.from_dict(dict(qc))
        fp8_config.dequantize = True
        return {"quantization_config": fp8_config}

    from transformers.utils import is_compressed_tensors_available

    if not is_compressed_tensors_available():
        raise ImportError(
            "This checkpoint is FP8 in compressed-tensors format. Install the "
            "'compressed-tensors' package (pip install 'hf-adapters-spyre[fp8]') "
            "to load it."
        )
    from transformers import CompressedTensorsConfig

    ct_config = CompressedTensorsConfig.from_dict(dict(qc))
    ct_config.dequantize = True
    return {"quantization_config": ct_config}


# ---------------------------------------------------------------------------
# FP8 weight storage (Phase 1: ``weight_only``)
# ---------------------------------------------------------------------------

FP8_DTYPES: dict[str, torch.dtype] = {
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}
DEFAULT_BLOCK_SIZE = (128, 128)


def _block_expand(
    scale: torch.Tensor, block_size: tuple[int, int], shape: tuple[int, int]
) -> torch.Tensor:
    """Expand a ``[ceil(out/br), ceil(in/bc)]`` block grid to one scale per element."""
    rows, cols = shape
    br, bc = block_size
    return scale.repeat_interleave(br, dim=0)[:rows].repeat_interleave(bc, dim=1)[
        :, :cols
    ]


def _aligned(index: torch.Tensor, size: int) -> bool:
    """Whether every new ``size``-block takes its rows from one old ``size``-block."""
    valid = index >= 0
    if not bool(valid.any()):
        return True
    new_block = torch.arange(index.numel(), device=index.device)[valid] // size
    old_block = index[valid] // size
    n = int(new_block.max()) + 1
    lo = torch.full((n,), torch.iinfo(torch.long).max, device=index.device)
    hi = torch.full((n,), -1, device=index.device, dtype=torch.long)
    lo = lo.scatter_reduce(0, new_block, old_block, reduce="amin")
    hi = hi.scatter_reduce(0, new_block, old_block, reduce="amax")
    used = hi >= 0
    return bool((lo[used] == hi[used]).all())


def _gather_block_scale(
    scale: torch.Tensor, index: torch.Tensor, block: int, length: int
) -> tuple[torch.Tensor, int]:
    """Block scales for rows ``index`` of a weight with ``block``-row scale blocks.

    Picks the largest divisor ``d`` of ``block`` for which every new ``d``-row
    block draws from a single old one (for a head padded 64 -> 128 that is 32),
    re-expresses the old scales at ``d`` rows (exact: each old block's scale is
    repeated), and gathers them. Returns the new scale grid and ``d``.
    """
    d = next(s for s in range(block, 0, -1) if block % s == 0 and _aligned(index, s))
    fine = scale.repeat_interleave(block // d, dim=0)[: -(-length // d)]
    new_blocks = -(-index.numel() // d)
    out = torch.ones(new_blocks, scale.shape[1], dtype=scale.dtype, device=scale.device)
    padded = torch.full((new_blocks * d,), -1, dtype=torch.long, device=index.device)
    padded[: index.numel()] = index
    per_block = padded.view(new_blocks, d)
    has_src = (per_block >= 0).any(dim=1)
    first_src = torch.where(per_block >= 0, per_block, per_block.new_full((), 1 << 62))
    first_src = first_src.amin(dim=1)
    out[has_src] = fine[first_src[has_src] // d]
    return out, d


def _expected_scale_shape(
    granularity: Granularity,
    shape: tuple[int, int],
    block_size: tuple[int, int] | None,
) -> tuple[int, int]:
    rows, cols = shape
    if granularity == "tensor":
        return (1, 1)
    if granularity == "channel":
        return (rows, 1)
    assert block_size is not None
    return (-(-rows // block_size[0]), -(-cols // block_size[1]))


def quantize_fp8(
    weight: torch.Tensor,
    granularity: Granularity,
    block_size: tuple[int, int] | None = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a dense ``[out, in]`` weight to FP8 with symmetric absmax scales.

    Uses the same convention as the Hub checkpoints: ``scale = absmax / fp8_max``
    and ``real ≈ fp8 * scale`` (FineGrainedFP8's ``weight_scale_inv`` and
    compressed-tensors' ``weight_scale`` are both multiplied in).

    Returns:
        ``(fp8_weight, scale)``; ``scale`` is float32 shaped ``[1, 1]``
        (tensor), ``[out, 1]`` (channel) or the block grid (block).
    """
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    if granularity == "block" and block_size is None:
        block_size = DEFAULT_BLOCK_SIZE
    fp8_max = torch.finfo(fp8_dtype).max
    w32 = weight.detach().to(torch.float32)
    rows, cols = w32.shape

    if granularity == "tensor":
        absmax = w32.abs().amax().reshape(1, 1)
    elif granularity == "channel":
        absmax = w32.abs().amax(dim=1, keepdim=True)
    elif granularity == "block":
        assert block_size is not None
        br, bc = block_size
        grid = _expected_scale_shape("block", (rows, cols), block_size)
        padded = w32.new_zeros(grid[0] * br, grid[1] * bc)
        padded[:rows, :cols] = w32.abs()
        absmax = padded.view(grid[0], br, grid[1], bc).amax(dim=(1, 3))
    else:
        raise ValueError(f"unknown granularity {granularity!r}")

    scale = absmax.clamp(min=torch.finfo(torch.float32).tiny) / fp8_max
    full_scale = (
        _block_expand(scale, block_size, (rows, cols))
        if granularity == "block" and block_size is not None
        else scale
    )
    q = (w32 / full_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale


def _target_device(
    fn: Callable[[torch.Tensor], torch.Tensor], bias: torch.Tensor | None
) -> torch.device:
    """Device ``fn`` (an ``nn.Module._apply`` function) moves tensors to."""
    if bias is not None:
        return bias.device  # already moved by fn
    probe = fn(torch.zeros(64, dtype=torch.bfloat16))
    return probe.device


def _fp8_to_spyre(
    weight: torch.Tensor, scale: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upload an FP8 weight and its float16 scale to Spyre.

    A host FP8 tensor copied to Spyre lands in the STANDARD layout, but the
    device's FP8 kernels (``fp8todl16``) read QFP8CH, so the values come back
    scrambled (torch-spyre issue 3033). Allocate a QFP8CH tensor with the
    device quantize op and ``copy_`` the host bytes into it instead, as
    torch-spyre's own tests do.
    """
    zeros = torch.zeros(weight.shape, dtype=torch.float16, device=device)
    one = torch.ones((), dtype=torch.float16, device=device)
    q = _spyre_qfp8ch_alloc()(zeros, one)
    if q.dtype != weight.dtype:
        raise ValueError(
            f"Spyre FP8 tensors are {q.dtype}; this layer stores {weight.dtype}"
        )
    q.copy_(weight.contiguous())
    return q, scale.to(device)


_QFP8CH_ALLOC: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None


def _spyre_qfp8ch_alloc() -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    global _QFP8CH_ALLOC
    if _QFP8CH_ALLOC is None:
        _QFP8CH_ALLOC = torch.compile(
            lambda x, s: torch.ops.spyre.quantize_fp8_with_scale(x, s), dynamic=False
        )
    return _QFP8CH_ALLOC


class SpyreFP8Linear(nn.Module):
    """``nn.Linear`` replacement that keeps its weight in FP8 (weight-only, W8A16).

    The weight lives in memory as 1-byte FP8 values plus a scale shared by the
    whole tensor, one output row, or one ``block_size`` tile. ``forward``
    dequantizes it to the input's dtype just in time and runs a regular
    ``F.linear`` — the math is the same as a dequantized-on-load model, only the
    stored weight is half the size of bf16/fp16.

    Dequantization mirrors Transformers' load-time path for both supported
    formats (FP8 → float32, multiply by the float32 scale, cast to the compute
    dtype), so a model built from these layers produces the same numbers as the
    same checkpoint loaded with ``dequantize=True``.

    Storage is chosen to survive ``model.to(dtype)``, which the Spyre move path
    calls on whole models:

    - the weight is kept as ``qweight``, a ``uint8`` *bit view* of the FP8
      tensor (the dtype is in ``fp8_dtype``), so a floating-point cast never
      touches it. There is deliberately no ``weight`` attribute: code written
      for ``nn.Linear`` that edits ``proj.weight`` must fail loudly here
      instead of silently operating on raw bytes;
    - ``weight_scale`` keeps its dtype (float32) across ``.to(dtype)``; only its
      device follows the module.

    ``bias`` (if any) is an ordinary parameter and follows the module dtype.

    Args:
        weight: FP8 tensor ``[out_features, in_features]`` (``float8_e4m3fn``
            or ``float8_e5m2``).
        weight_scale: ``[1, 1]`` / scalar (tensor), ``[out, 1]`` / ``[out]``
            (channel) or ``[ceil(out/br), ceil(in/bc)]`` (block).
        granularity: ``"tensor"``, ``"channel"`` or ``"block"``.
        block_size: ``(rows, cols)`` of a scale block; required for ``"block"``.
        bias: Optional ``[out_features]`` bias.
    """

    # Buffers registered in __init__ (typed here for mypy).
    qweight: torch.Tensor
    weight_scale: torch.Tensor

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        granularity: Granularity,
        block_size: tuple[int, int] | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if weight.dtype not in FP8_DTYPES.values():
            raise ValueError(f"weight must be an FP8 tensor, got {weight.dtype}")
        if weight.dim() != 2:
            raise ValueError(f"weight must be 2-D, got shape {tuple(weight.shape)}")
        if granularity not in ("tensor", "channel", "block"):
            raise ValueError(f"unknown granularity {granularity!r}")
        if granularity == "block":
            if block_size is None:
                raise ValueError("block granularity needs block_size")
            block_size = (int(block_size[0]), int(block_size[1]))
        else:
            block_size = None

        out_features, in_features = weight.shape
        expected = _expected_scale_shape(
            granularity, (out_features, in_features), block_size
        )
        scale = weight_scale.detach().to(torch.float32)
        if scale.numel() == expected[0] * expected[1]:
            scale = scale.reshape(expected)
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"{granularity} scale for a {out_features}x{in_features} weight must "
                f"have shape {expected}, got {tuple(weight_scale.shape)}"
            )
        if bias is not None and tuple(bias.shape) != (out_features,):
            raise ValueError(
                f"bias must have shape ({out_features},), got {tuple(bias.shape)}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.granularity: Granularity = granularity
        self.block_size = block_size
        self.fp8_dtype = weight.dtype
        # dtype of the dense weight this layer replaces (informational; set by
        # convert_to_spyre_fp8).
        self.dense_dtype = torch.bfloat16
        self.register_buffer(
            "qweight", weight.detach().contiguous().view(torch.uint8), persistent=True
        )
        self.register_buffer("weight_scale", scale.contiguous(), persistent=True)
        self.bias = (
            nn.Parameter(bias.detach().clone(), requires_grad=False)
            if bias is not None
            else None
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        granularity: Granularity,
        block_size: tuple[int, int] | None = None,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> SpyreFP8Linear:
        """Quantize an existing dense ``nn.Linear`` (absmax scales)."""
        if granularity == "block" and block_size is None:
            block_size = DEFAULT_BLOCK_SIZE
        q, scale = quantize_fp8(linear.weight, granularity, block_size, fp8_dtype)
        return cls(
            q,
            scale,
            granularity=granularity,
            block_size=block_size,
            bias=linear.bias,
        )

    def fp8_weight(self) -> torch.Tensor:
        """The stored weight as an FP8 tensor (a view, no copy)."""
        if self.qweight.dtype in FP8_DTYPES.values():
            return self.qweight  # on Spyre: stored as FP8 directly
        return self.qweight.view(self.fp8_dtype)

    @property
    def on_spyre(self) -> bool:
        return self.qweight.device.type == "spyre"

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Materialize the dense ``[out, in]`` weight in ``dtype``.

        Host: FP8 -> float32 x float32 scale -> ``dtype`` (Transformers'
        load-time order, so it matches ``fp8_mode="dequantize"`` exactly).
        Spyre has no float32: FP8 -> float16 x float16 scale -> ``dtype``
        (``fp8todl16`` on the device), equal to the host result up to float16
        rounding of the product. On Spyre this returns a transposed view
        (the weight is stored ``[in, out]``, see ``_dequantize_on_spyre_t``).
        """
        if self.on_spyre:
            return self._dequantize_on_spyre(dtype)
        w = self.fp8_weight().to(torch.float32)
        scale = self.weight_scale.to(torch.float32)
        if self.granularity == "block":
            assert self.block_size is not None
            scale = _block_expand(scale, self.block_size, (w.shape[0], w.shape[1]))
        return (w * scale).to(dtype)

    def _dequantize_on_spyre_t(self, dtype: torch.dtype) -> torch.Tensor:
        """Dense ``[in, out]`` (transposed) weight on Spyre.

        On Spyre the weight is stored transposed: dequantizing ``[in, out]``
        yields the stick layout the matmul reads, so no device re-layout
        (``ReStickifyOpHBM``) runs between the convert and the matmul.
        """
        w = self.qweight.to(torch.float16)
        scale = self.weight_scale  # float16, transposed; block grids row-expanded
        if self.granularity == "block":
            assert self.block_size is not None
            # Expand the block columns with a 0/1 matmul ([in, out/br] @
            # [out/br, out]): exact, and ~3.6x faster on Spyre than
            # repeat_interleave (a [in, out/br, br] reshape does not compile).
            expand = self._buffers.get("scale_expand")
            if expand is None:
                raise RuntimeError(
                    "block-scale SpyreFP8Linear on Spyre lost scale_expand"
                )
            scale = scale @ expand
        return (w * scale).to(dtype)

    def _dequantize_on_spyre(self, dtype: torch.dtype) -> torch.Tensor:
        return self._dequantize_on_spyre_t(dtype).t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        if self.on_spyre:
            out = torch.matmul(x, self._dequantize_on_spyre_t(x.dtype))
            return out if bias is None else out + bias
        return F.linear(x, self.dequantize(x.dtype), bias)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> SpyreFP8Linear:
        """Move with the module, but never let a dtype cast touch the FP8 state.

        ``fn`` may cast (``model.to(bf16)``) and may be torch-spyre's DMA
        upload, which converts every tensor to the model dtype. The FP8 bytes
        and the scale are therefore moved here, by device only; ``fn`` only
        sees the bias.
        """
        qweight = self._buffers.pop("qweight")
        scale = self._buffers.pop("weight_scale")
        expand = self._buffers.pop("scale_expand", None)
        if qweight is None or scale is None:
            raise RuntimeError("SpyreFP8Linear lost its qweight / weight_scale")
        try:
            super()._apply(fn, recurse)
            device = _target_device(fn, self.bias)
        finally:
            self._buffers["qweight"] = qweight
            self._buffers["weight_scale"] = scale
            if expand is not None:
                self._buffers["scale_expand"] = expand
        if device.type == "spyre" and not self.on_spyre:
            self._buffers["qweight"], self._buffers["weight_scale"] = _fp8_to_spyre(
                self.fp8_weight().t().contiguous(),
                self._host_spyre_scale(scale),
                device,
            )
            if self.granularity == "block":
                self._buffers["scale_expand"] = self._block_expand_matrix().to(device)
                self._non_persistent_buffers_set.add("scale_expand")
        elif device.type != "spyre" and self.on_spyre:
            self._buffers.pop("scale_expand", None)
            self._non_persistent_buffers_set.discard("scale_expand")
            self._buffers["qweight"] = (
                qweight.to(device).t().contiguous().view(torch.uint8)
            )
            self._buffers["weight_scale"] = self._scale_from_spyre(scale.to(device))
        elif device != qweight.device:
            self._buffers["qweight"] = qweight.to(device)
            self._buffers["weight_scale"] = scale.to(device)
        return self

    def _host_spyre_scale(self, scale: torch.Tensor) -> torch.Tensor:
        """Host scale in the device form: float16, transposed like the weight.

        Tensor ``[1, 1]``, channel ``[1, out]``, block ``[in, ceil(out/br)]``
        (the grid transposed, rows expanded to one per input column).
        """
        scale = scale.t()
        if self.granularity == "block":
            assert self.block_size is not None
            scale = scale.repeat_interleave(self.block_size[1], dim=0)[
                : self.in_features
            ]
        return scale.to(torch.float16).contiguous()

    def _block_expand_matrix(self) -> torch.Tensor:
        """0/1 float16 ``[ceil(out/br), out]``: column ``o`` picks block ``o // br``."""
        assert self.block_size is not None
        cols = torch.arange(self.out_features)
        blocks = -(-self.out_features // self.block_size[0])
        expand = torch.zeros(blocks, self.out_features, dtype=torch.float16)
        expand[cols // self.block_size[0], cols] = 1
        return expand

    def _scale_from_spyre(self, scale: torch.Tensor) -> torch.Tensor:
        scale = scale.to(torch.float32)
        if self.granularity == "block":
            assert self.block_size is not None
            scale = scale[:: self.block_size[1]]
        return scale.t().contiguous()

    # --- exact structural edits (padding, permutes, TP shards) -----------------
    #
    # Each returns a new layer whose dequantized weight is exactly the same
    # gather applied to ``self.dequantize()``: FP8 bytes are copied, never
    # re-rounded. ``index[i]`` is the source row/column of new row/column ``i``;
    # ``-1`` makes it zero (FP8 byte 0 is +0.0 in both formats).

    def select_rows(self, index: torch.Tensor) -> SpyreFP8Linear:
        """New layer with output rows ``index`` (``-1`` = zero row, zero bias)."""
        index = index.to(dtype=torch.long, device=self.qweight.device)
        valid = index >= 0
        src = index.clamp(min=0)
        q = self.qweight[src]
        q[~valid] = 0

        scale = self.weight_scale
        block = self.block_size
        if self.granularity == "channel":
            scale = scale[src].clone()
            scale[~valid] = 1.0
        elif self.granularity == "block":
            assert block is not None
            scale, rows = _gather_block_scale(scale, index, block[0], self.out_features)
            block = (rows, block[1])

        bias = None
        if self.bias is not None:
            bias = self.bias.detach()[src].clone()
            bias[~valid] = 0
        return self._like(q, scale, block, bias)

    def select_cols(self, index: torch.Tensor) -> SpyreFP8Linear:
        """New layer with input columns ``index`` (``-1`` = zero column)."""
        index = index.to(dtype=torch.long, device=self.qweight.device)
        valid = index >= 0
        src = index.clamp(min=0)
        q = self.qweight[:, src]
        q[:, ~valid] = 0

        scale = self.weight_scale
        block = self.block_size
        if self.granularity == "block":
            assert block is not None
            scale_t, cols = _gather_block_scale(
                scale.t(), index, block[1], self.in_features
            )
            scale = scale_t.t()
            block = (block[0], cols)

        bias = None if self.bias is None else self.bias.detach().clone()
        return self._like(q, scale, block, bias)

    def assign_from(self, other: SpyreFP8Linear) -> None:
        """Take ``other``'s weight, scales and shape in place.

        Keeps this module object (and any hooks registered on it, e.g. TP
        all-reduces) while its contents become ``other``'s.
        """
        self.qweight = other.qweight
        self.weight_scale = other.weight_scale
        self.granularity = other.granularity
        self.block_size = other.block_size
        self.fp8_dtype = other.fp8_dtype
        self.in_features = other.in_features
        self.out_features = other.out_features
        self.bias = other.bias

    def _like(
        self,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        block_size: tuple[int, int] | None,
        bias: torch.Tensor | None,
    ) -> SpyreFP8Linear:
        layer = SpyreFP8Linear(
            qweight.contiguous().view(self.fp8_dtype),
            scale.contiguous(),
            granularity=self.granularity,
            block_size=block_size,
            bias=bias,
        )
        layer.dense_dtype = self.dense_dtype
        return layer

    def extra_repr(self) -> str:
        fmt = next(k for k, v in FP8_DTYPES.items() if v == self.fp8_dtype)
        block = f", block_size={self.block_size}" if self.block_size else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, fp8={fmt}, "
            f"granularity={self.granularity}{block}"
        )


# ---------------------------------------------------------------------------
# Loading FP8 checkpoints into SpyreFP8Linear (``fp8_mode="weight_only"``)
# ---------------------------------------------------------------------------

FP8Mode = Literal["dequantize", "weight_only"]
FP8_MODES: tuple[str, ...] = ("dequantize", "weight_only")
FP8_MODE_ENV = "HF_ADAPTERS_FP8_MODE"


def resolve_fp8_mode(fp8_mode: str | None) -> str:
    """The FP8 mode to use: the explicit argument, else ``$HF_ADAPTERS_FP8_MODE``.

    Callers that don't pass ``fp8_mode`` (``None``) get ``"dequantize"`` unless
    the environment variable picks another mode, so a whole run (e.g. the test
    suite with ``--fp8-mode weight_only``) can switch every FP8 load at once.
    Unquantized checkpoints ignore the mode either way.
    """
    import os

    mode = fp8_mode if fp8_mode is not None else os.environ.get(FP8_MODE_ENV, "")
    mode = mode or "dequantize"
    if mode not in FP8_MODES:
        source = "fp8_mode" if fp8_mode is not None else f"${FP8_MODE_ENV}"
        raise ValueError(f"{source} must be one of {FP8_MODES}, got {mode!r}")
    return mode


_SCALE_SUFFIXES = ("weight_scale_inv", "weight_scale")


def _checkpoint_files(model_path: str, subfolder: str = "") -> list[str]:
    """Local ``*.safetensors`` files of a checkpoint (downloads only if missing)."""
    import glob
    import os

    root = model_path
    if not os.path.isdir(root):
        from huggingface_hub import snapshot_download

        patterns = ["*.safetensors", "*.safetensors.index.json"]
        if subfolder:
            patterns = [f"{subfolder}/{p}" for p in patterns]
        root = snapshot_download(model_path, allow_patterns=patterns)
    if subfolder:
        root = os.path.join(root, subfolder)
    files = sorted(glob.glob(os.path.join(root, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No *.safetensors files in {root}")
    return files


def _scale_layout(
    scale: torch.Tensor,
    weight_shape: tuple[int, int],
    scheme: FP8Scheme,
) -> tuple[Granularity, tuple[int, int] | None]:
    """Infer one tensor's scale granularity from the scale's shape."""
    rows, cols = weight_shape
    if scale.numel() == 1:
        return "tensor", None
    if scale.numel() == rows and (scale.dim() == 1 or scale.shape[-1] == 1):
        return "channel", None
    block = scheme.block_size or DEFAULT_BLOCK_SIZE
    grid = _expected_scale_shape("block", weight_shape, block)
    if tuple(scale.shape) == grid:
        return "block", block
    raise ValueError(
        f"cannot match scale shape {tuple(scale.shape)} to a {rows}x{cols} weight "
        f"(tensor, channel or {block} blocks)"
    )


def _tp_placement(module: nn.Module) -> tuple[str, Any] | None:
    """``(style name, device mesh)`` a Spyre TP style attached, else ``None``."""
    style_name = getattr(module, "_hf_tp_plan", None)
    mesh = getattr(module, "_hf_device_mesh", None)
    if not isinstance(style_name, str) or mesh is None:
        return None
    return style_name, mesh


def _tp_style(style_name: str) -> Any:
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES

    from hf_adapters.spyre_tensor_parallel import register_spyre_tp_styles

    register_spyre_tp_styles()
    if style_name not in ALL_PARALLEL_STYLES:
        raise ValueError(f"unknown tensor-parallel style {style_name!r}")
    return ALL_PARALLEL_STYLES[style_name]


def shard_fp8_linear_for_tp(
    layer: SpyreFP8Linear,
    local_shape: tuple[int, int],
    style_name: str,
    mesh: Any,
    *,
    name: str = "<linear>",
) -> SpyreFP8Linear:
    """Cut this rank's shard out of a full (unsharded) ``SpyreFP8Linear``.

    Uses the same split as the Spyre TP styles
    (``Shard.local_shard_size_and_offset``): colwise styles shard the output
    rows over the mesh, grouped-colwise styles over ``num_shards`` groups of
    adjacent ranks, rowwise styles the input columns. Scales move with their
    rows / columns; block scales that a shard boundary splits are refined
    exactly (see ``SpyreFP8Linear.select_rows``).

    Raises:
        ValueError: ``local_shape`` is not one rank's shard of the layer.
    """
    from torch.distributed.tensor import Shard

    from hf_adapters.spyre_tensor_parallel import SPYRE_GROUPED_COLWISE_PREFIX

    full = (layer.out_features, layer.in_features)
    if full == local_shape:
        return layer
    dims = [d for d in (0, 1) if full[d] != local_shape[d]]
    if len(dims) != 1:
        raise ValueError(
            f"{name}: loaded shard {local_shape} of a {full} FP8 weight is "
            "sharded on both dimensions"
        )
    dim = dims[0]
    world = int(mesh.size())
    num_shards = world
    if style_name.startswith(SPYRE_GROUPED_COLWISE_PREFIX):
        num_shards = int(style_name.rsplit("_", 1)[1])
    shard_rank = int(mesh.get_local_rank()) // (world // num_shards)
    size, offset = Shard.local_shard_size_and_offset(full[dim], num_shards, shard_rank)
    if size != local_shape[dim]:
        raise ValueError(
            f"{name}: loaded shard {local_shape} is not rank {shard_rank}/"
            f"{num_shards} of a {full} FP8 weight ({style_name})"
        )
    index = torch.arange(offset, offset + size)
    return layer.select_rows(index) if dim == 0 else layer.select_cols(index)


def install_fp8_tp_forward(
    layer: SpyreFP8Linear,
    global_shape: tuple[int, int],
    style_name: str,
    mesh: Any,
) -> None:
    """Give a sharded ``SpyreFP8Linear`` the TP forward its dense layer had.

    The TP styles wrap ``forward`` of the module they were installed on; the
    replacement layer needs the same wrapping (all-reduce after rowwise,
    gather after colwise-gather-output, ...).
    """
    from hf_adapters.spyre_tensor_parallel import SpyreRowwiseParallel

    style = _tp_style(style_name)
    local_out, local_in = layer.out_features, layer.in_features
    if isinstance(style, SpyreRowwiseParallel):
        # The style's own forward adds the (replicated) bias after the
        # reduction; the local partial must therefore be computed without it.
        def rowwise_forward(input: torch.Tensor) -> torch.Tensor:
            args, _ = style.transform_inputs_pre_forward(layer, (input,), {}, mesh)
            x = args[0]
            output = F.linear(x, layer.dequantize(x.dtype))
            result: torch.Tensor = style.transform_output_post_forward(
                layer, output, mesh
            )
            return result

        setattr(layer, "_hf_device_mesh", mesh)
        setattr(layer, "_hf_tp_plan", style_name)
        setattr(layer, "forward", rowwise_forward)
        return
    # Colwise-type styles derive the local size from the global one.
    layer.out_features, layer.in_features = global_shape
    style.install_forward(layer, mesh)
    layer.out_features, layer.in_features = local_out, local_in


def _checkpoint_key_renamer(model: nn.Module) -> Callable[[str], str]:
    """Map a checkpoint tensor name to the loaded model's parameter name.

    Transformers renames keys on load for several architectures; for example,
    Mistral3 / LLaVA checkpoints store ``language_model.model.layers.N...``,
    which loads as ``model.language_model.layers.N...``. This applies the same
    ``WeightRenaming`` rules and ``base_model_prefix`` handling that
    ``from_pretrained`` used. Converters (dequantize, expert fusion) are left
    out: they change tensors, not the names this lookup needs. Falls back to
    the identity when the model is not a Transformers ``PreTrainedModel``.
    """
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming, rename_source_key
        from transformers.modeling_utils import PreTrainedModel
    except ImportError:
        return lambda key: key
    if not isinstance(model, PreTrainedModel):
        return lambda key: key
    try:
        transforms = get_model_conversion_mapping(model)
    # Best effort: on any failure keep the old behaviour (checkpoint names as-is).
    except Exception:  # noqa: BLE001
        return lambda key: key
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    prefix = getattr(model, "base_model_prefix", None) or None
    meta = dict.fromkeys(model.state_dict().keys(), True)

    def rename(key: str) -> str:
        renamed, _ = rename_source_key(
            key, renamings, [], base_model_prefix=prefix, meta_state_dict=meta
        )
        return renamed

    return rename


def convert_to_spyre_fp8(
    model: nn.Module,
    model_path: str,
    scheme: FP8Scheme,
    *,
    subfolder: str = "",
    verify: bool = True,
) -> int:
    """Replace dequantized linears with ``SpyreFP8Linear`` built from the checkpoint.

    ``model`` was loaded with ``dequantize=True`` (it provides the structure,
    names and everything that is not FP8). Each ``nn.Linear`` whose
    ``<name>.weight`` is stored as FP8 in the checkpoint, next to a
    ``weight_scale_inv`` / ``weight_scale``, is replaced by a ``SpyreFP8Linear``
    holding those exact bytes and scales; its dense weight is released.
    Linears the checkpoint keeps in high precision (``lm_head``, routers, ...)
    are left as they are.

    Args:
        model: Model loaded with ``fp8_load_kwargs`` (dequantized).
        model_path: Same path / Hub id the model was loaded from.
        scheme: ``detect_fp8_scheme`` of that checkpoint.
        subfolder: Checkpoint subfolder (SentenceTransformers layouts).
        verify: Check each new layer dequantizes to the weight Transformers
            loaded (catches key or layout mismatches). Costs one dequantize
            per layer at load time.

    Returns:
        Number of linears converted; also stored as ``model._spyre_fp8_converted``.

    Raises:
        ValueError: A layer's FP8 tensors don't match the loaded module, or
            ``verify`` found a different dequantized weight.
    """
    import warnings

    from safetensors import safe_open

    modules = dict(model.named_modules())
    to_model_key = _checkpoint_key_renamer(model)
    converted = 0
    replaced_on_device = False
    unmatched: list[str] = []
    expert_tensors: dict[
        str, dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]
    ] = {}
    for path in _checkpoint_files(model_path, subfolder):
        with safe_open(path, framework="pt") as f:
            keys = set(f.keys())
            for key in sorted(keys):
                if not key.endswith(".weight"):
                    continue
                prefix = key[: -len("weight")]
                scale_key = next(
                    (prefix + s for s in _SCALE_SUFFIXES if prefix + s in keys), None
                )
                if scale_key is None:
                    continue
                if not str(f.get_slice(key).get_dtype()).startswith("F8"):
                    continue
                model_key = to_model_key(key)
                name = (
                    model_key[: -len(".weight")]
                    if model_key.endswith(".weight")
                    else prefix[:-1]
                )
                module = modules.get(name)
                expert = _EXPERT_KEY.match(name)
                if module is None and expert is not None:
                    # One expert of a fused 3-D experts module: collect, and
                    # build the FP8 pools once the whole layer is read.
                    owner = expert.group("experts")
                    expert_tensors.setdefault(owner, {})[
                        (int(expert.group("e")), expert.group("proj"))
                    ] = (f.get_tensor(key), f.get_tensor(scale_key))
                    continue
                if not isinstance(module, nn.Linear):
                    unmatched.append(name)
                    continue

                q = f.get_tensor(key)
                if q.dtype not in FP8_DTYPES.values():
                    raise ValueError(f"{key}: unsupported FP8 dtype {q.dtype}")
                shape = (int(q.shape[0]), int(q.shape[1]))
                local_shape = (int(module.weight.shape[0]), int(module.weight.shape[1]))
                tp = _tp_placement(module)
                if shape != local_shape and tp is None:
                    raise ValueError(
                        f"{key}: checkpoint shape {shape} != loaded {local_shape}"
                    )
                scale = f.get_tensor(scale_key)
                granularity, block = _scale_layout(scale, shape, scheme)
                layer = SpyreFP8Linear(
                    q, scale, granularity=granularity, block_size=block
                )
                if tp is not None:
                    # Tensor parallel: HF loaded this rank's shard of the
                    # dense weight; cut the same rows / columns (and their
                    # scales) out of the full FP8 tensor.
                    style_name, mesh = tp
                    layer = shard_fp8_linear_for_tp(
                        layer, local_shape, style_name, mesh, name=name
                    )
                if module.bias is not None:
                    layer.bias = nn.Parameter(
                        module.bias.detach().clone(), requires_grad=False
                    )
                layer.dense_dtype = module.weight.dtype
                if verify:
                    # Check on the host, before any move: the host dequantize
                    # is Transformers' load-time math, so it is bit-exact. A TP
                    # shard is already on the card, which has no aten::equal.
                    dense = module.weight.detach().cpu()
                    restored = layer.dequantize(dense.dtype)
                    if not torch.equal(restored, dense):
                        err = (restored.float() - dense.float()).abs().max().item()
                        raise ValueError(
                            f"{name}: FP8 weight does not reproduce the loaded "
                            f"weight (max abs diff {err:.3g})"
                        )
                if tp is not None:
                    layer.to(module.weight.device)
                    install_fp8_tp_forward(layer, shape, *tp)
                    replaced_on_device = True
                parent_name, _, attr = name.rpartition(".")
                parent = modules[parent_name] if parent_name else model
                setattr(parent, attr, layer)
                modules[name] = layer
                converted += 1

    converted_experts = 0
    for owner, per_expert in expert_tensors.items():
        experts_module = modules.get(owner)
        if experts_module is None or not isinstance(
            experts_module._parameters.get("gate_up_proj"), torch.Tensor
        ):
            unmatched.append(owner)
            continue
        try:
            fp8_experts = _stack_expert_tensors(owner, experts_module, per_expert)
        except ValueError as error:
            # e.g. 128x128 block scales along the fused dims: keep this layer's
            # experts dequantized rather than fail the load.
            warnings.warn(f"{owner}: experts stay dequantized ({error})", stacklevel=2)
            continue
        _install_fp8_experts(owner, experts_module, fp8_experts, verify)
        converted_experts += 1
    setattr(model, "_spyre_fp8_converted_experts", converted_experts)

    if unmatched:
        warnings.warn(
            f"{len(unmatched)} FP8 tensors in the checkpoint have no matching "
            f"nn.Linear in the loaded model and stay dequantized "
            f"(e.g. {unmatched[0]!r}).",
            stacklevel=2,
        )
    if converted == 0 and converted_experts == 0:
        warnings.warn(
            "fp8_mode='weight_only': no layer was converted to FP8; the model "
            "runs dequantized.",
            stacklevel=2,
        )
    if replaced_on_device:
        # The TP-wrapped dense layers we replaced form reference cycles (their
        # forward closures hold the module), so their card-resident bf16
        # shards stay allocated until the cycle collector runs. Free them now.
        gc.collect()
    # nn.Module attribute set dynamically, like the other ``_spyre_*`` markers.
    setattr(model, "_spyre_fp8_converted", converted)
    return converted


# ---------------------------------------------------------------------------
# FP8 MoE experts (``fp8_mode="weight_only"``)
# ---------------------------------------------------------------------------
#
# Transformers 5 holds the experts of a MoE layer as fused 3-D parameters
# (``gate_up_proj`` ``[E, 2I, H]``, ``down_proj`` ``[E, H, I]``) on one
# ``*Experts`` module, not as ``nn.Linear``s, so ``SpyreFP8Linear`` cannot
# stand in for them. ``FP8ExpertWeights`` keeps the checkpoint's FP8 bytes in
# the same fused shapes plus one scale per expert output row (a per-tensor
# scale is that row scale repeated, exactly). ``prepare_moe_expert_weights``
# (hf_common) uploads them to the card as FP8 expert pools; the expert loops
# convert a gathered expert to fp16 and multiply its scale in the tile.

_EXPERT_KEY = re.compile(
    r"^(?P<experts>.+\.experts)\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)$"
)


class FP8ExpertWeights:
    """FP8 expert weights of one MoE layer, in Transformers' fused layout.

    Attributes:
        gate_up: FP8 ``[E, 2I, H]`` (gate rows first, then up rows).
        down: FP8 ``[E, H, I]``.
        gate_up_scale: float32 ``[E, 2I]``, one scale per output row.
        down_scale: float32 ``[E, H]``.
        dense_dtype: dtype of the dense parameters these replace.

    Only per-tensor and per-channel scales are held; 128x128 block scales
    along the fused dims are not (the experts stay dequantized, see
    ``convert_to_spyre_fp8``). Plain attributes, not module buffers: the
    model's ``.to()`` must not cast or move the bytes;
    ``prepare_moe_expert_weights`` uploads them explicitly.
    """

    def __init__(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_scale: torch.Tensor,
        dense_dtype: torch.dtype,
    ) -> None:
        if gate_up.dtype not in FP8_DTYPES.values() or down.dtype != gate_up.dtype:
            raise ValueError(
                f"expert weights must share one FP8 dtype, got {gate_up.dtype} / "
                f"{down.dtype}"
            )
        experts, two_i, hidden = gate_up.shape
        if tuple(down.shape) != (experts, hidden, two_i // 2):
            raise ValueError(
                f"down_proj {tuple(down.shape)} does not match gate_up_proj "
                f"{tuple(gate_up.shape)}"
            )
        if tuple(gate_up_scale.shape) != (experts, two_i) or tuple(
            down_scale.shape
        ) != (experts, hidden):
            raise ValueError("expert scales must be one per output row")
        self.fp8_dtype = gate_up.dtype
        self.gate_up = gate_up.contiguous()
        self.down = down.contiguous()
        self.gate_up_scale = gate_up_scale.to(torch.float32).contiguous()
        self.down_scale = down_scale.to(torch.float32).contiguous()
        self.dense_dtype = dense_dtype

    @property
    def num_experts(self) -> int:
        return int(self.gate_up.shape[0])

    @property
    def intermediate_size(self) -> int:
        return int(self.gate_up.shape[1]) // 2

    def dense_gate_up(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Dequantized ``[E, 2I, H]`` (Transformers' load-time math)."""
        self._host()
        w = self.gate_up.to(torch.float32) * self.gate_up_scale[..., None]
        return w.to(dtype or self.dense_dtype)

    def dense_down(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Dequantized ``[E, H, I]``."""
        self._host()
        w = self.down.to(torch.float32) * self.down_scale[..., None]
        return w.to(dtype or self.dense_dtype)

    def release_host(self) -> None:
        """Drop the host bytes once the pools are on the card."""
        empty = torch.empty(0, dtype=self.fp8_dtype)
        self.gate_up = self.down = empty
        self.on_device = True

    def _host(self) -> None:
        if getattr(self, "on_device", False):
            raise RuntimeError(
                "FP8 experts were moved to Spyre; their host weights were released"
            )

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.gate_up, self.down, self.gate_up_scale, self.down_scale)
        )


_FP8_EXPERT_CLASSES: dict[type, type] = {}


def _fp8_experts_class(cls: type) -> type:
    """Subclass of an ``*Experts`` class whose fused weights dequantize on access.

    Keeps the stock (host) forward of a converted experts module working, e.g.
    the CPU reference of a test run with ``--fp8-mode weight_only``. The Spyre
    path never reads these properties: ``prepare_moe_expert_weights`` takes
    the FP8 pools from ``_spyre_fp8_experts`` instead.
    """
    sub = _FP8_EXPERT_CLASSES.get(cls)
    if sub is not None:
        return sub

    def gate_up_proj(self: nn.Module) -> torch.Tensor:
        fp8: FP8ExpertWeights = getattr(self, "_spyre_fp8_experts")
        return fp8.dense_gate_up()

    def down_proj(self: nn.Module) -> torch.Tensor:
        fp8: FP8ExpertWeights = getattr(self, "_spyre_fp8_experts")
        return fp8.dense_down()

    sub = type(
        f"SpyreFP8{cls.__name__}",
        (cls,),
        {"gate_up_proj": property(gate_up_proj), "down_proj": property(down_proj)},
    )
    _FP8_EXPERT_CLASSES[cls] = sub
    return sub


def fp8_expert_weights(experts: nn.Module) -> FP8ExpertWeights | None:
    """The FP8 weights of a converted experts module, else ``None``."""
    fp8 = getattr(experts, "_spyre_fp8_experts", None)
    return fp8 if isinstance(fp8, FP8ExpertWeights) else None


def _row_scale(scale: torch.Tensor, rows: int, name: str) -> torch.Tensor:
    """One float32 scale per output row, from a per-tensor or per-row scale."""
    scale = scale.detach().to(torch.float32).reshape(-1)
    if scale.numel() == 1:
        return scale.expand(rows).clone()
    if scale.numel() == rows:
        return scale.clone()
    raise ValueError(
        f"{name}: expert scale with {scale.numel()} values for {rows} rows; only "
        "per-tensor and per-channel expert scales are kept in FP8"
    )


def _stack_expert_tensors(
    name: str,
    module: nn.Module,
    per_expert: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]],
) -> FP8ExpertWeights:
    """Build the fused FP8 pools from per-expert checkpoint tensors."""
    gate_up_param = module._parameters.get("gate_up_proj")
    down_param = module._parameters.get("down_proj")
    if gate_up_param is None or down_param is None:
        raise ValueError(f"{name}: no fused gate_up_proj / down_proj parameters")
    experts, two_i, hidden = (int(s) for s in gate_up_param.shape)
    inter = two_i // 2
    missing = [
        (e, p)
        for e in range(experts)
        for p in ("gate_proj", "up_proj", "down_proj")
        if (e, p) not in per_expert
    ]
    if missing:
        raise ValueError(f"{name}: checkpoint lacks FP8 experts {missing[:3]}")
    fp8_dtype = per_expert[(0, "gate_proj")][0].dtype
    gate_up = torch.empty(experts, two_i, hidden, dtype=fp8_dtype)
    down = torch.empty(experts, hidden, inter, dtype=fp8_dtype)
    gu_scale = torch.empty(experts, two_i)
    d_scale = torch.empty(experts, hidden)
    for e in range(experts):
        for p, rows in (
            ("gate_proj", slice(0, inter)),
            ("up_proj", slice(inter, two_i)),
        ):
            q, s = per_expert[(e, p)]
            if tuple(q.shape) != (inter, hidden):
                raise ValueError(f"{name}.{e}.{p}: shape {tuple(q.shape)}")
            gate_up[e, rows] = q
            gu_scale[e, rows] = _row_scale(s, inter, f"{name}.{e}.{p}")
        q, s = per_expert[(e, "down_proj")]
        if tuple(q.shape) != (hidden, inter):
            raise ValueError(f"{name}.{e}.down_proj: shape {tuple(q.shape)}")
        down[e] = q
        d_scale[e] = _row_scale(s, hidden, f"{name}.{e}.down_proj")
    return FP8ExpertWeights(gate_up, down, gu_scale, d_scale, gate_up_param.dtype)


def _install_fp8_experts(
    name: str, module: nn.Module, fp8: FP8ExpertWeights, verify: bool
) -> None:
    """Swap an experts module's dense fused weights for ``fp8``."""
    gate_up_param = module._parameters["gate_up_proj"]
    down_param = module._parameters["down_proj"]
    if gate_up_param is None or down_param is None:
        raise ValueError(f"{name}: experts module has no fused expert weights")
    if tuple(gate_up_param.shape) != tuple(fp8.gate_up.shape) or tuple(
        down_param.shape
    ) != tuple(fp8.down.shape):
        raise ValueError(
            f"{name}: FP8 experts {tuple(fp8.gate_up.shape)} / "
            f"{tuple(fp8.down.shape)} != loaded {tuple(gate_up_param.shape)} / "
            f"{tuple(down_param.shape)} (sharded experts are not supported)"
        )
    if verify:
        for label, dense, restored in (
            ("gate_up_proj", gate_up_param, fp8.dense_gate_up(gate_up_param.dtype)),
            ("down_proj", down_param, fp8.dense_down(down_param.dtype)),
        ):
            if not torch.equal(restored, dense.detach().cpu()):
                err = (restored.float() - dense.detach().float()).abs().max().item()
                raise ValueError(
                    f"{name}.{label}: FP8 experts do not reproduce the loaded "
                    f"weight (max abs diff {err:.3g})"
                )
    del module.gate_up_proj
    del module.down_proj
    module.__class__ = _fp8_experts_class(type(module))
    setattr(module, "_spyre_fp8_experts", fp8)
