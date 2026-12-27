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

"""``bind_method`` / ``weak_method``: per-instance overrides without cycles."""

import functools
import gc
import inspect
import sys
import weakref
from collections.abc import Iterator

import pytest
import torch

hf_common = sys.modules["hf_adapters.hf_common"]


class _Scale(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((8,), 2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _patched_forward(self: _Scale, x: torch.Tensor, *, bias: float = 0.0):
    """Scale, then shift."""
    return x * self.weight + bias


@pytest.fixture
def gc_disabled() -> Iterator[None]:
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def test_bound_override_behaves_like_a_bound_method():
    module = _Scale()
    hf_common.bind_method(module, "forward", _patched_forward)

    torch.testing.assert_close(module(torch.ones(8), bias=1.0), torch.full((8,), 3.0))
    assert module.forward.__func__ is _patched_forward
    assert module.forward.__name__ == "_patched_forward"
    assert (
        str(inspect.signature(module.forward))
        == "(x: torch.Tensor, *, bias: float = 0.0)"
    )


def test_bound_override_does_not_keep_its_owner_alive(gc_disabled):
    module = _Scale()
    hf_common.bind_method(module, "forward", _patched_forward)
    forward = module.forward
    owner = weakref.ref(module)

    del module

    assert owner() is None
    with pytest.raises(ReferenceError, match="_patched_forward"):
        forward(torch.ones(8))


def test_bound_partial_reports_its_freed_owner(gc_disabled):
    # A ``functools.partial`` has no ``__qualname__``; the error must still be
    # a ``ReferenceError`` naming the wrapped function.
    module = _Scale()
    hf_common.bind_method(
        module, "forward", functools.partial(_patched_forward, bias=1.0)
    )
    torch.testing.assert_close(module(torch.ones(8)), torch.full((8,), 3.0))
    forward = module.forward

    del module

    with pytest.raises(ReferenceError, match="_patched_forward"):
        forward(torch.ones(8))


def test_weak_method_wrapper_does_not_keep_its_owner_alive(gc_disabled):
    module = _Scale()
    original = hf_common.weak_method(module, "forward")

    def forward(self: _Scale, x: torch.Tensor) -> torch.Tensor:
        return original(x) + 1

    hf_common.bind_method(module, "forward", forward)
    torch.testing.assert_close(module(torch.ones(8)), torch.full((8,), 2.0))
    owner = weakref.ref(module)

    del module

    assert owner() is None


def test_shared_compiled_function_does_not_recompile_per_module():
    # Adapters compile one block function and call it for every layer. A guard
    # on each override's identity would recompile per layer and, with
    # ``fullgraph=True``, fail once the recompile limit is reached.
    modules = [_Scale() for _ in range(10)]
    for module in modules:
        hf_common.bind_method(module, "forward", _patched_forward)

    torch._dynamo.reset()
    with torch._dynamo.config.patch(recompile_limit=1):
        compiled = torch.compile(
            lambda m, x: m(x, bias=1.0) * 2,
            fullgraph=True,
            dynamic=False,
            backend="eager",
        )
        for module in modules:
            torch.testing.assert_close(
                compiled(module, torch.ones(8)), torch.full((8,), 6.0)
            )
