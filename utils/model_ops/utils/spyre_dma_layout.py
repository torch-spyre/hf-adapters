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

"""Predict which device layout ``model.to("spyre")`` gives each model tensor.

torch-spyre's ``patch_module_to_for_spyre()`` turns ``model.to("spyre")`` into
``load_model_to_spyre(model, dtype=dtype)``, which uploads every parameter in
one of a few layouts (``torch_spyre/model_utils.py``):

* ``_dma_to_spyre_dim_order_swapped`` for a 2D ``nn.Linear`` weight,
* ``_dma_to_spyre_indirect_access`` for a 2D ``nn.Embedding`` weight whose
  hidden dim is a multiple of the Spyre stick size,
* the default layout (or the FP8 kernel layout) for everything else.

This module repeats that decision without importing torch_spyre, so it runs
where the model actually lives (CUDA or CPU). The device is ignored: every
tensor is treated as if it were about to be moved to Spyre.

The layout belongs to the *parameter*, not to the op that reads it. It is
chosen from the type of the module that first holds the parameter in
``load_model_to_spyre``'s walk, so a tied LM head read by ``F.linear`` still
has the embedding's indirect-access layout. That is why the query takes the
root model and the op's argument tensor rather than an op.
"""

from __future__ import annotations

import enum

import torch
from torch import nn

__all__ = ["SpyreDmaKind", "spyre_dma_kinds", "spyre_dma_kind"]


class SpyreDmaKind(enum.Enum):
    """The torch-spyre upload function a model tensor goes through."""

    # _dma_to_spyre_indirect_access: gather layout, vocab dim outermost.
    INDIRECT_ACCESS = "indirect_access"
    # _dma_to_spyre_dim_order_swapped: dim_order=[1, 0], stick on out_features.
    DIM_ORDER_SWAPPED = "dim_order_swapped"
    # Anything else: default layout, FP8 kernel layout, buffers, tensors under
    # a module that overrides _apply, and tensors the model does not own.
    OTHER = "other"


# Elements per 128-byte stick, by host dtype, as SpyreTensorLayout(shape,
# dtype).elems_per_stick() reports it. It depends on the *device* format, not
# the host itemsize: bf16 and bool are stored as fp16, int64 as int32, uint8 as
# uint32.
_ELEMS_PER_STICK = {
    torch.float16: 64,
    torch.bfloat16: 64,
    torch.float32: 32,
    torch.int8: 128,
    torch.int16: 64,
    torch.int32: 32,
    torch.int64: 32,
    torch.bool: 64,
    torch.uint8: 32,
    torch.float8_e4m3fn: 128,
}


def _elems_per_stick(dtype: torch.dtype) -> int:
    try:
        return _ELEMS_PER_STICK[dtype]
    except KeyError:
        # torch-spyre raises here too ("Spyre backend does not support dtype").
        raise ValueError(f"Spyre has no stick size for dtype {dtype}") from None


def _module_overrides_apply(module: nn.Module) -> bool:
    """Same test as torch-spyre: such a module moves its own subtree."""
    apply = module._apply
    return getattr(apply, "__func__", apply) is not nn.Module._apply


def _parameter_kind(
    module: nn.Module,
    name: str,
    param: torch.Tensor,
    dtype: torch.dtype | None,
    use_fp8_weights: bool,
) -> SpyreDmaKind:
    """Repeat ``_transfer_module`` + ``_upload_parameter`` for one parameter."""
    is_linear = isinstance(module, nn.Linear)
    is_embedding = isinstance(module, nn.Embedding)
    is_2d_weight = name == "weight" and param.ndim == 2
    if (
        use_fp8_weights
        and is_linear
        and is_2d_weight
        and param.dtype == torch.float8_e4m3fn
    ):
        return SpyreDmaKind.OTHER  # _dma_to_spyre_fp8_kernel
    if is_linear and is_2d_weight:
        return SpyreDmaKind.DIM_ORDER_SWAPPED
    if is_embedding and is_2d_weight:
        dev_dtype = dtype if dtype is not None else param.dtype
        # Otherwise torch-spyre warns and falls back to the default layout.
        if param.shape[1] % _elems_per_stick(dev_dtype) == 0:
            return SpyreDmaKind.INDIRECT_ACCESS
    return SpyreDmaKind.OTHER


def spyre_dma_kinds(
    model: nn.Module,
    *,
    dtype: torch.dtype | None = None,
    use_fp8_weights: bool = False,
) -> dict[str, SpyreDmaKind]:
    """Map every parameter and buffer path of ``model`` to its upload kind.

    Args:
        model: the module ``.to("spyre")`` is called on. It must be the root,
            not a submodule: which module first holds a tied parameter, and
            whether an ancestor overrides ``_apply``, depend on the whole walk.
        dtype: the dtype passed to ``.to("spyre", dtype)``, if any. It decides
            the stick size for the embedding check.
        use_fp8_weights: as in ``load_model_to_spyre`` (True for
            ``load_fp8_model_to_spyre``; ``.to("spyre")`` uses False).

    Every path that reaches a tensor is listed, including the second path of a
    tied parameter, which gets the kind of its first holder.
    """
    kinds: dict[str, SpyreDmaKind] = {}
    seen_modules: set[int] = set()
    # id(param) -> kind of its first holder; tied parameters reuse it.
    seen_params: dict[int, SpyreDmaKind] = {}

    def walk(module: nn.Module, prefix: str) -> None:
        if id(module) in seen_modules:
            return
        seen_modules.add(id(module))

        def path(name: str) -> str:
            return f"{prefix}.{name}" if prefix else name

        if _module_overrides_apply(module):
            # torch-spyre moves the whole subtree with module._apply and the
            # default layout, and does not record these parameters as seen.
            for name, _ in module.named_parameters(remove_duplicate=False):
                kinds.setdefault(path(name), SpyreDmaKind.OTHER)
            for name, _ in module.named_buffers(remove_duplicate=False):
                kinds.setdefault(path(name), SpyreDmaKind.OTHER)
            return

        # Children before the module's own tensors, as in _transfer_module.
        for child_name, child in module.named_children():
            walk(child, path(child_name))

        for name, param in module._parameters.items():
            if param is None:
                continue
            if id(param) not in seen_params:
                seen_params[id(param)] = _parameter_kind(
                    module, name, param, dtype, use_fp8_weights
                )
            kinds[path(name)] = seen_params[id(param)]

        for name, buf in module._buffers.items():
            if buf is not None:
                kinds[path(name)] = SpyreDmaKind.OTHER

    walk(model, "")
    return kinds


def spyre_dma_kind(
    model: nn.Module,
    tensor: torch.Tensor | str,
    *,
    dtype: torch.dtype | None = None,
    use_fp8_weights: bool = False,
) -> SpyreDmaKind:
    """Return the upload kind of one op argument once ``model`` is on Spyre.

    Args:
        model: the root module ``.to("spyre")`` is called on.
        tensor: the op's argument, either the tensor object itself (a
            parameter or buffer of ``model``) or its dotted path, as in
            ``model.named_parameters()`` (for example
            ``"model.embed_tokens.weight"``). A tensor that ``model`` does not
            own, such as an activation, is ``OTHER``; an unknown path raises
            ``KeyError``.
        dtype, use_fp8_weights: as in ``spyre_dma_kinds``.
    """
    kinds = spyre_dma_kinds(model, dtype=dtype, use_fp8_weights=use_fp8_weights)
    if isinstance(tensor, str):
        if tensor not in kinds:
            raise KeyError(f"{tensor!r} is not a parameter or buffer of the model")
        return kinds[tensor]
    named = list(model.named_parameters(remove_duplicate=False)) + list(
        model.named_buffers(remove_duplicate=False)
    )
    for name, t in named:
        # A module reachable by two paths (torch.compile's _orig_mod) is walked
        # once, so only one of the paths to its tensors is in ``kinds``.
        if t is tensor and name in kinds:
            return kinds[name]
    return SpyreDmaKind.OTHER
