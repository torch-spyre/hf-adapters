"""Weekly inference placement and its CSV/ClickHouse/JUnit transport.

Run with pytest --noconftest; torch-spyre and hardware are not required.
"""

from __future__ import annotations

import csv
import json
import sys
import types
import warnings
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from tests.spyre.weekly_generation.capability_junit import junit, read_rows
from tests.spyre.weekly_generation.sink.capability_write import (
    capability_results,
    rows_from_pending,
)
from tests.spyre.weekly_generation.sink.clickhouse_sink import ClickHouseResultSink
from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
from tests.spyre.weekly_generation.spyre_execution import (
    SpyreExecution,
    collect_spyre_execution,
    spyre_inference,
)
from tests.spyre.weekly_generation.table_schema import RESULT_COLUMNS


class _FallbackWarning(UserWarning):
    pass


@pytest.fixture(autouse=True)
def fallback_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("torch_spyre.ops.fallbacks")
    module.FallbackWarning = _FallbackWarning  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_spyre.ops.fallbacks", module)


def test_explicit_cpu_compute_and_reference_isolation() -> None:
    with collect_spyre_execution() as execution:
        torch.ones(3).cos()  # CPU reference: must not be observed.
        with spyre_inference():
            torch.ones(3).sin()
        torch.ones(3).tan()  # Accuracy comparison: also excluded.
    assert "aten.sin.default" in execution.cpu_ops
    assert "aten.cos.default" not in execution.cpu_ops
    assert "aten.tan.default" not in execution.cpu_ops
    assert execution.fully_on_spyre is False


def test_allocations_transfers_and_views_are_not_compute() -> None:
    x: torch.Tensor = torch.empty(4)
    with collect_spyre_execution() as execution:
        with spyre_inference():
            x.detach_().clone().to(device="cpu", dtype=torch.float64).view(
                2, 2
            ).t().contiguous().expand_as(torch.empty(2, 2)).detach()
    assert execution.cpu_ops == set()


def test_fake_cpu_tensors_are_not_runtime_compute() -> None:
    with collect_spyre_execution() as execution:
        with spyre_inference(), FakeTensorMode():
            torch.ones(3).sin()
    assert execution.cpu_ops == set()


def test_fallbacks_are_seen_for_every_model_and_logs_preserved() -> None:
    with warnings.catch_warnings(record=True) as logged:
        warnings.simplefilter("once", _FallbackWarning)
        for _ in range(2):
            with collect_spyre_execution() as execution:
                with spyre_inference():
                    warnings.warn(
                        "aten.sin.default is falling back to cpu", _FallbackWarning
                    )
            assert execution.cpu_ops == {"aten.sin.default"}
            assert execution.fully_on_spyre is False
    assert any("aten.sin.default" in str(w.message) for w in logged)


def test_failed_scope_restores_observation_and_preserves_warning() -> None:
    with pytest.warns(_FallbackWarning, match="aten.cos.default"):
        with collect_spyre_execution() as execution:
            with pytest.raises(RuntimeError, match="failed"):
                with spyre_inference():
                    warnings.warn(
                        "aten.cos.default is falling back to cpu", _FallbackWarning
                    )
                    raise RuntimeError("failed")
    assert execution.started == 1 and execution.completed == 0
    assert execution.cpu_ops == {"aten.cos.default"}
    # Ordinary test calls after collection do not activate the detector.
    with spyre_inference():
        torch.ones(2).sin()
    assert execution.cpu_ops == {"aten.cos.default"}


def test_true_requires_completed_spyre_inference() -> None:
    execution = SpyreExecution()
    assert execution.fully_on_spyre is None
    execution.started = 1
    execution.saw_spyre = True
    assert execution.fully_on_spyre is None
    execution.completed = 1
    assert execution.fully_on_spyre is True
    execution.cpu_ops.add("aten.embedding.default")
    assert execution.fully_on_spyre is False


def test_older_runtime_cannot_certify_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(TorchDispatchMode, "ignore_compile_internals")
    with collect_spyre_execution() as execution:
        with spyre_inference():
            execution.saw_spyre = True
    assert not execution.detection_available
    assert execution.fully_on_spyre is None


def test_missing_fallback_api_does_not_fail_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(sys.modules["torch_spyre.ops.fallbacks"], "FallbackWarning")
    with collect_spyre_execution() as execution:
        with spyre_inference():
            execution.saw_spyre = True
    assert execution.fully_on_spyre is None


def test_mode_preserves_compilation_and_cached_runtime_fallbacks() -> None:
    compilations = 0

    def backend(
        graph: torch.fx.GraphModule, inputs: list[torch.Tensor]
    ) -> Callable[..., Any]:
        nonlocal compilations
        compilations += 1

        def run(*args: torch.Tensor) -> Any:
            warnings.warn("aten.sin.default is falling back to cpu", _FallbackWarning)
            return graph(*args)

        return run

    def forward(x: torch.Tensor) -> torch.Tensor:
        return x.sin()

    compiled: Callable[..., torch.Tensor] = torch.compile(
        forward, backend=backend, fullgraph=True
    )
    x: torch.Tensor = torch.ones(4)
    for _ in range(2):
        with pytest.warns(_FallbackWarning):
            with collect_spyre_execution() as execution:
                with spyre_inference():
                    result: torch.Tensor = compiled(x)
        torch.testing.assert_close(result, x.sin())
        assert "aten.sin.default" in execution.cpu_ops
        assert execution.fully_on_spyre is False
    assert compilations == 1


@pytest.mark.parametrize("fully_on_spyre", [True, False, None])
def test_csv_clickhouse_and_junit_round_trip(
    tmp_path: Path, fully_on_spyre: bool | None
) -> None:
    fields: dict[str, Any] = {
        "model_name": "org/model",
        "config_class": "C",
        "adapter_name": "hf_test",
        "added_date": None,
        "snapshot_date": date(2026, 12, 9),
        "verified_on_cpu": True,
        "verified_on_gpu": False,
        "verified_on_spyre": True,
        "curated": False,
        "num_downloads": 1,
        "family": "f",
        "architecture": "A",
        "parameters_number": 1,
        "failure_category": None,
        "error": None,
        "fully_on_spyre": fully_on_spyre,
        "cpu_ops": ("aten.embedding.default",) if fully_on_spyre is False else (),
    }
    path: Path = tmp_path / "scan-generative.csv"
    with CsvResultSink(path) as sink:
        sink.add_entry(**fields)
    with path.open(newline="") as fh:
        csv_row: dict[str, str] = next(csv.DictReader(fh))
    assert csv_row["fully_on_spyre"] == (
        "" if fully_on_spyre is None else str(fully_on_spyre)
    )
    assert json.loads(csv_row["cpu_ops"]) == list(fields["cpu_ops"])

    # Exercise the actual positional buffer, without connecting to a database.
    ch_sink: ClickHouseResultSink = object.__new__(ClickHouseResultSink)
    ch_sink._pending = []
    ch_sink.add_entry(**fields)
    buffered: list[dict[str, Any]] = rows_from_pending(ch_sink._pending, RESULT_COLUMNS)
    results: list[dict[str, Any]] = capability_results(buffered)
    cpu, spyre = results
    assert "fully_on_spyre" not in cpu["props"]
    if fully_on_spyre is None:
        assert "fully_on_spyre" not in spyre["props"]
    else:
        assert spyre["props"]["fully_on_spyre"] == str(fully_on_spyre)

    tree = junit(read_rows([path]))
    case = tree.getroot().findall("testcase")[1]
    props: dict[str | None, str | None] = {
        p.get("name"): p.get("value") for p in case.iter("property")
    }
    assert props.get("capability.prop.fully_on_spyre") == (
        None if fully_on_spyre is None else str(fully_on_spyre)
    )
    assert props["capability.prop.cpu_ops"] == spyre["props"]["cpu_ops"]


def test_legacy_csv_does_not_become_fully_on_spyre(tmp_path: Path) -> None:
    path: Path = tmp_path / "old-generative.csv"
    path.write_text("model_name,verified_on_spyre\norg/model,True\n")
    results: list[dict[str, Any]] = capability_results(read_rows([path]))
    assert all("fully_on_spyre" not in row["props"] for row in results)


@pytest.mark.parametrize("mode", ["generative", "embedding", "vision"])
def test_worker_propagates_inference_evidence(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from tests.spyre.weekly_generation import weekly_sub_process as worker
    from tests.spyre.weekly_generation.model_type import ModelType

    def cpu_load(**kwargs: Any) -> tuple[bool, None]:
        torch.ones(3).cos()
        return True, None

    def compare(model_path: str) -> tuple[list[Any], list[Any]]:
        torch.ones(3).tan()
        with spyre_inference():
            torch.ones(3).sin()
        return [], []

    def cpu_generate(**kwargs: Any) -> tuple[bool, None]:
        return True, None

    monkeypatch.setattr(worker, "_load_on_cpu", cpu_load)
    monkeypatch.setattr(worker, "_cpu_generate", cpu_generate)
    module_path, entry = {
        "generative": (
            "tests.spyre.test_e2e_token_compare_spyre",
            "token_compare_spyre",
        ),
        "embedding": (
            "tests.spyre.test_e2e_embed_compare_spyre",
            "embed_compare_spyre",
        ),
        "vision": ("tests.spyre.test_vlm_e2e_spyre", "vlm_compare_spyre"),
    }[mode]
    module = types.ModuleType(module_path)
    setattr(module, entry, compare)
    module.VLMCpuReferenceError = RuntimeError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module_path, module)
    result: dict[str, Any] = worker.eval_model("org/model", module, ModelType(mode))
    assert result["correct"] is True
    assert result["fully_on_spyre"] is False
    assert "aten.sin.default" in result["cpu_ops"]
    assert "aten.cos.default" not in result["cpu_ops"]
    assert "aten.tan.default" not in result["cpu_ops"]
