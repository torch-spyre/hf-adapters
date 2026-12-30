# Copyright 2026 The Torch-Spyre Authors.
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

"""Spyre numerics shared by Mamba-2 and Gated DeltaNet.

These recurrences update state in fp32. At compiled graph boundaries the
state travels as two fp16 tensors because fp32 inputs have a different
device layout from values upcast inside the graph.

Spyre's exp has about 11 bits of precision. Refine it with log and use a
Taylor expansion for decays near one to avoid drift over many steps.
"""

import torch

HILO_SCALE = 1024.0
# exp(-20) = 2e-9 stands in for anything smaller, so log never sees 0.
EXP_CLAMP = 20.0


def core_dtype(dtype: torch.dtype) -> torch.dtype:
    """Keep fp32 for CPU references and use fp16 for 16-bit models.

    On Spyre, upcasting bf16 and fp16 inside a graph produces incompatible
    fp32 layouts. Use the same input dtype as the fp16 state tensors.
    """
    return torch.float32 if dtype == torch.float32 else torch.float16


def split_hilo(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Host split of fp32 ``x`` into fp16 ``(hi, lo)`` with ``x ~= hi + lo / 1024``."""
    x = x.float()
    hi = x.half().float()
    lo = ((x - hi) * HILO_SCALE).half()
    return hi.half(), lo


def join_hilo(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    return hi.to(torch.float32) + lo.to(torch.float32) * (1.0 / HILO_SCALE)


def split_hilo_in_graph(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an fp32 state using casts supported inside a compiled graph."""
    hi = x.to(torch.float16)
    lo = ((x - hi.to(x.dtype)) * HILO_SCALE).to(torch.float16)
    return hi, lo


def _exp(x: torch.Tensor) -> torch.Tensor:
    """fp32-accurate ``exp`` from the card's ``exp`` and ``log``."""
    x = torch.clamp(x, -EXP_CLAMP, EXP_CLAMP)
    e0 = torch.exp(x)
    return e0 * (1.0 + (x - torch.log(e0)))


def exp_nonpos(x: torch.Tensor) -> torch.Tensor:
    """``exp(x)`` for ``x <= 0`` with an error relative to ``1 - exp(x)``."""
    t = 1.0 + x / 9.0
    for n in (8, 7, 6, 5, 4, 3, 2):
        t = 1.0 + (x / float(n)) * t
    near = 1.0 + x * t
    return torch.where(x > -0.5, near, _exp(x))


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + _exp(-x))


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * sigmoid(x)


def softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) + torch.log(1.0 + _exp(-torch.abs(x)))
