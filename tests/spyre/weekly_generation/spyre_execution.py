"""Observe tensor computation in the weekly scan's Spyre inference stages.

CPU references, checkpoint loading and accuracy comparisons are outside the
instrumented scopes. Inference includes host-side tensor work such as embedding
lookups, pooling, masks and token selection. Allocations, transfers and tensor
metadata operations do not count as computation.

The dispatch mode ignores compiler internals so it neither disables compilation
nor mistakes tracing/constant folding for inference. Compiled Spyre CPU fallbacks
are observed via torch-spyre's runtime FallbackWarning (including cache hits).
Older PyTorch versions without that mode contract cannot certify a True verdict.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import torch
from torch._ops import OpOverload
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

# These operations manage storage or metadata rather than calculate values.
_NON_COMPUTE: frozenset[str] = frozenset(
    {
        "alias",
        "as_strided",
        "detach",
        "detach_",
        "empty",
        "empty_like",
        "empty_strided",
        "lift_fresh",
        "lift_fresh_copy",
        "view",
        "_unsafe_view",
        "reshape",
        "slice",
        "select",
        "squeeze",
        "unsqueeze",
        "expand",
        "expand_as",
        "transpose",
        "permute",
        "t",
        "split",
        "split_with_sizes",
        "unbind",
        "clone",
        "contiguous",
        "copy_",
        "_to_copy",
        "to",
        "resize_",
        "set_",
    }
)


@dataclass
class SpyreExecution:
    """One model's evidence, shared across prefill/decode/inference scopes."""

    cpu_ops: set[str] = field(default_factory=set)
    started: int = 0
    completed: int = 0
    saw_spyre: bool = False
    detection_available: bool = True

    @property
    def fully_on_spyre(self) -> bool | None:
        if self.cpu_ops:
            return False
        if (
            not self.detection_available
            or self.started == 0
            or self.completed != self.started
        ):
            return None
        return self.saw_spyre


_ACTIVE: ContextVar[SpyreExecution | None] = ContextVar("spyre_execution", default=None)


class _ExecutionMode(TorchDispatchMode):
    def __init__(self, execution: SpyreExecution) -> None:
        super().__init__()
        self.execution = execution

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        inputs: list[Any] = tree_leaves((args, kwargs))
        result: Any = func(*args, **kwargs)
        output_values: list[Any] = tree_leaves(result)
        tensors: list[torch.Tensor] = [
            value
            for value in inputs + output_values
            if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor)
        ]
        self.execution.saw_spyre |= any(t.device.type == "spyre" for t in tensors)
        name: str = func._schema.name.split("::", 1)[-1]
        outputs: list[torch.Tensor] = [
            value
            for value in output_values
            if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor)
        ]
        # A CPU scalar input can feed a device kernel without CPU computation.
        cpu_compute: bool = any(t.device.type == "cpu" for t in outputs) or (
            not outputs
            and any(t.device.type == "cpu" for t in tensors)
            and not any(t.device.type == "spyre" for t in tensors)
        )
        if name not in _NON_COMPUTE and cpu_compute:
            self.execution.cpu_ops.add(str(func))
        return result


@contextmanager
def collect_spyre_execution() -> Iterator[SpyreExecution]:
    """Enable observation for one model; ordinary test runs remain uninstrumented."""
    execution = SpyreExecution()
    token = _ACTIVE.set(execution)
    try:
        yield execution
    finally:
        _ACTIVE.reset(token)


@contextmanager
def spyre_inference() -> Iterator[None]:
    """Mark only the adapter inference half of an accuracy test for observation."""
    execution: SpyreExecution | None = _ACTIVE.get()
    if execution is None:
        yield
        return

    try:
        from torch_spyre.ops.fallbacks import FallbackWarning
    except ImportError:
        FallbackWarning = None

    execution.started += 1
    available: bool = hasattr(TorchDispatchMode, "ignore_compile_internals")
    execution.detection_available &= available and FallbackWarning is not None
    try:
        with warnings.catch_warnings(record=True) as caught:
            # torch-spyre normally emits each warning only once per process. Every
            # model must observe it, including later models in the same worker.
            if FallbackWarning is not None:
                warnings.simplefilter("always", FallbackWarning)
            try:
                if available:
                    with _ExecutionMode(execution):
                        yield
                else:
                    yield
                execution.completed += 1
            finally:
                for warning in caught:
                    if FallbackWarning is not None and issubclass(
                        warning.category, FallbackWarning
                    ):
                        execution.cpu_ops.add(
                            str(warning.message).split(" is falling back to ", 1)[0]
                        )
    finally:
        # Preserve diagnostics, including when inference raises, after restoring
        # the caller's filters. Replaying a diagnostic must not mask its error.
        unwinding: bool = sys.exc_info()[0] is not None
        for warning in caught:
            try:
                warnings.warn_explicit(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
            except Warning:
                if not unwinding:
                    raise
