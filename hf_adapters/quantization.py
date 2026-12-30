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

"""FP8 checkpoint support: detect the scheme and dequantize it on load.

FP8 checkpoints store each weight as a 1-byte float plus a scale shared by a
tensor, an output row, or a 128x128 block (``real ≈ fp8 * scale``). Spyre runs
these models in bf16/fp16: Transformers multiplies the scales back in while
loading, and the adapter sees an ordinary bf16/fp16 model with the same memory
and speed as the unquantized checkpoint. There is no switch; every FP8
checkpoint loads this way.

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

from dataclasses import dataclass
from typing import Any, Literal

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
# they did before FP8 support: no FP8 kwargs.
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
