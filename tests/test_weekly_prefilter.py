"""Unit tests for the weekly-scan pre-filter.

Lives at the ``tests/`` root rather than under ``tests/spyre/`` (Spyre hardware)
or ``tests/cpu/`` (torch fixtures), following ``test_adapter_coverage.py``: run
with ``pytest --noconftest`` so the torch-importing root conftest is bypassed and
only ``pytest`` itself is needed. See test_pull_request.yaml's adapter-coverage
job for the same pattern.

``prefilter_models`` takes no sink — it decides and writes nothing — so the
pre-filter tests need no storage backend at all, which is what keeps them
runnable on an interpreter with no database driver (the concrete sinks import
``clickhouse_connect`` transitively). Tests that do need a real sink are gated on
``requires_sink`` and import one inside the test body.
"""

from __future__ import annotations

import importlib.util
import inspect
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.spyre.weekly_generation.failure_categories import (
    FAILURE_CATEGORY_ARCH_EXCLUDED,
    FAILURE_CATEGORY_MODEL_TOO_LARGE,
    MAX_NUMBER_PARAMS,
)
from tests.spyre.weekly_generation.model_prefilter import prefilter_models
from tests.spyre.weekly_generation.model_type import ModelType

if TYPE_CHECKING:
    from tests.spyre.weekly_generation.sink.result_sink import ResultSink

# The concrete sinks pull in clickhouse_connect transitively; the pre-filter and
# its stub sink must not. Gating at class level (rather than importing
# CsvResultSink at module scope) keeps the pure tests runnable with no DB driver.
requires_sink = pytest.mark.skipif(
    importlib.util.find_spec("clickhouse_connect") is None,
    reason="clickhouse_connect not installed (the ClickHouse sink imports it)",
)

# Subprocess tests below need the repo root as cwd to import from tests/.
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _filter(
    rows: list[dict],
    *,
    max_params: int = MAX_NUMBER_PARAMS,
):
    """Run the pre-filter over *rows*."""
    return prefilter_models(rows, max_params=max_params)


def _row(model_id: str, **overrides: object) -> dict:
    """A catalog row that passes every filter unless *overrides* say otherwise.

    ``curated`` is present because both producers stamp it — ``model_fetcher.fetch``
    with False, ``load_by_name`` with True — so a row reaching the pre-filter or the
    skip writer always has the key. Omitting it here would let those consumers read
    it with a default they do not need.
    """
    row: dict = {
        "model_id": model_id,
        "downloads": 100,
        "parameters": 1_000_000_000,
        "is_moe": False,
        "config_class": "LlamaConfig",
        "model_type": "llama",
        "architectures": "LlamaForCausalLM",
        "curated": False,
    }
    row.update(overrides)
    return row


class TestFilterBranches:
    def test_clean_row_is_kept(self) -> None:
        result = _filter([_row("org/ok")])
        assert [r["model_id"] for r in result.keep] == ["org/ok"]
        assert result.skipped == []

    def test_too_large(self) -> None:
        result = _filter([_row("org/huge", parameters=999)], max_params=100)
        assert result.keep == []
        assert result.skipped[0].failure_category == FAILURE_CATEGORY_MODEL_TOO_LARGE

    def test_exactly_at_the_limit_is_kept(self) -> None:
        """The guard is ``>`` not ``>=`` — a model exactly at the cap is fine."""
        result = _filter([_row("org/edge", parameters=100)], max_params=100)
        assert [r["model_id"] for r in result.keep] == ["org/edge"]

    def test_moe_is_kept_for_worker_classification(self) -> None:
        result = _filter([_row("org/moe", is_moe=True)])
        assert [row["model_id"] for row in result.keep] == ["org/moe"]
        assert result.skipped == []

    def test_arch_excluded_model_is_skipped(self, monkeypatch) -> None:
        """issue #767: the exclusion gate covers every selection source."""
        monkeypatch.setattr(
            "tests.spyre.weekly_generation.model_prefilter._arch_excluded_paths",
            lambda: {"Qwen/Qwen3-0.6B"},
        )
        result = _filter([_row("Qwen/Qwen3-0.6B"), _row("org/ok")])
        assert [r["model_id"] for r in result.keep] == ["org/ok"]
        assert result.skipped[0].failure_category == FAILURE_CATEGORY_ARCH_EXCLUDED

    def test_arch_exclusion_applies_to_curated_rows_too(self, monkeypatch) -> None:
        """Curated bypasses the ranked gates, but not the arch exclusion."""
        monkeypatch.setattr(
            "tests.spyre.weekly_generation.model_prefilter._arch_excluded_paths",
            lambda: {"org/curated-bad"},
        )
        result = _filter([_row("org/curated-bad", curated=True)])
        assert result.keep == []
        assert result.skipped[0].failure_category == FAILURE_CATEGORY_ARCH_EXCLUDED


class TestPrefilterIsPure:
    """``prefilter_models`` decides and writes nothing.

    Recording the terminal rows is ``write_skipped_rows``' job, called separately
    by ``fetch_and_filter``. That split is what lets this function be called with
    no sink at all — and these tests run with no database driver installed.
    """

    def test_takes_no_sink(self) -> None:
        """A sink parameter would reintroduce the dependency this split removed."""
        params = inspect.signature(prefilter_models).parameters
        assert "sink" not in params
        assert set(params) == {"models", "max_params"}

    def test_every_model_lands_in_exactly_one_list(self) -> None:
        rows = [
            _row("org/a"),
            _row("org/b", is_moe=True),
            _row("org/c", parameters=10**15),
        ]
        result = _filter(rows)
        assert len(result.keep) + len(result.skipped) == len(rows)
        assert [r["model_id"] for r in result.keep] == ["org/a", "org/b"]
        assert [s.row["model_id"] for s in result.skipped] == ["org/c"]


class TestParameterCoercion:
    @pytest.mark.parametrize("value", [None, "", "not-a-number", object()])
    def test_unknown_size_is_kept_for_the_in_worker_backstop(
        self, value: object
    ) -> None:
        """Unsizable rows must NOT be treated as zero-parameter or as too large.

        There is no worker-side size check to fall back on, so such a model is
        judged by whether it actually loads. That matches the behaviour before
        this filter moved upstream: the parent's guard skipped unsizable rows
        too, and no in-worker check ever existed despite a comment claiming one.
        """
        result = _filter([_row("org/unknown", parameters=value)], max_params=100)
        assert [r["model_id"] for r in result.keep] == ["org/unknown"]

    def test_numeric_string_is_compared_as_a_number(self) -> None:
        """A stringified count must not be compared lexicographically."""
        result = _filter([_row("org/str", parameters="999")], max_params=100)
        assert result.keep == []
        assert result.skipped[0].failure_category == FAILURE_CATEGORY_MODEL_TOO_LARGE

    def test_zero_parameters_is_kept(self) -> None:
        result = _filter([_row("org/zero", parameters=0)])
        assert [r["model_id"] for r in result.keep] == ["org/zero"]


class TestOrderAndTallies:
    def test_keep_preserves_input_order(self) -> None:
        """The tier router and shard chunker rely on downloads-descending order."""
        rows = [_row(f"org/m{i}", downloads=1000 - i) for i in range(20)]
        rows[11]["parameters"] = 10**15
        result = _filter(rows)

        kept = [r["model_id"] for r in result.keep]
        assert kept == sorted(kept, key=lambda m: -(1000 - int(m.split("m")[1])))
        assert "org/m11" not in kept
        assert len(kept) == 19

    def test_counts_reconcile_with_the_input(self) -> None:
        rows = [
            _row("org/a"),
            _row("org/b", is_moe=True),
            _row("org/c", parameters=10**15),
            _row("org/d"),
        ]
        result = _filter(rows)
        counts = result.counts
        assert counts["keep"] == 3
        assert counts[FAILURE_CATEGORY_MODEL_TOO_LARGE] == 1
        assert sum(counts.values()) == len(rows)

    def test_empty_input(self) -> None:
        result = _filter([])
        assert result.keep == []
        assert result.counts == {"keep": 0}

    def test_rows_are_returned_by_identity(self) -> None:
        """The same dict objects come back, so a caller's pop() still applies."""
        row = _row("org/same")
        result = _filter([row])
        assert result.keep[0] is row


class TestModelType:
    """ModelType must format as its bare value, not as ``ModelType.GENERATIVE``.

    It reaches shard filenames, the GHA matrix, and operator-facing log lines. A
    plain ``(str, Enum)`` inherits ``Enum.__str__`` and renders the qualified
    name, which is how shard files were once written as
    ``ModelType.GENERATIVE-x1-shard-000.json``.
    """

    @pytest.mark.parametrize("member", list(ModelType))
    def test_str_and_format_are_the_value(self, member: ModelType) -> None:
        assert str(member) == member.value
        assert f"{member}" == member.value
        assert f"{member}-x1-shard-000.json" == f"{member.value}-x1-shard-000.json"

    @pytest.mark.parametrize("member", list(ModelType))
    def test_json_serializable_as_the_value(self, member: ModelType) -> None:
        """The GHA matrix is emitted as JSON and read back by the workflow."""
        import json

        assert json.dumps({"mode": member}) == f'{{"mode": "{member.value}"}}'

    def test_round_trips_from_the_cli_string(self) -> None:
        """--mode / --model-type pass the raw string through ModelType(...)."""
        assert ModelType("generative") is ModelType.GENERATIVE
        assert ModelType("embedding") is ModelType.EMBEDDING
        assert ModelType("vision") is ModelType.VISION

    def test_values_match_the_cli_choices(self) -> None:
        assert {m.value for m in ModelType} == {"generative", "embedding", "vision"}


class TestTopKDefaults:
    """Vision fetches a smaller catalog: VLMs are far slower per model."""

    def test_every_model_type_has_a_default(self) -> None:
        from tests.spyre.weekly_generation.model_type import DEFAULT_TOP_K

        assert set(DEFAULT_TOP_K) == set(ModelType)
        assert DEFAULT_TOP_K[ModelType.VISION] == 100

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [("generative", 1000), ("embedding", 1000), ("vision", 100)],
    )
    def test_fetch_top_k_defaults_follow_the_mode(
        self, mode: str, expected: int
    ) -> None:
        from tests.spyre.weekly_generation.weekly_test import _parse_args

        args = _parse_args(["--mode", mode, "--fetch", "--snapshot-date", "2026-12-02"])
        assert (args.top_k_downloads, args.top_k_trending) == (expected, expected)

    def test_explicit_fetch_top_k_wins_over_the_mode_default(self) -> None:
        from tests.spyre.weekly_generation.weekly_test import _parse_args

        args = _parse_args(
            [
                "--mode", "vision", "--fetch", "--snapshot-date", "2026-12-02",
                "--top-k-downloads", "7", "--top-k-trending", "0",
            ]
        )  # fmt: skip
        assert (args.top_k_downloads, args.top_k_trending) == (7, 0)

    def test_top_k_without_fetch_is_rejected(self) -> None:
        from tests.spyre.weekly_generation.weekly_test import _parse_args

        with pytest.raises(SystemExit):
            _parse_args(
                [
                    "--mode", "vision", "--model-list-file", "x.json",
                    "--snapshot-date", "2026-12-02", "--top-k-downloads", "5",
                ]
            )  # fmt: skip


@requires_sink
class TestWriteSkippedRows:
    def test_writes_one_row_per_skipped_model(self, tmp_path) -> None:
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
        from tests.spyre.weekly_generation.skip_writer import write_skipped_rows

        csv_path = tmp_path / "out.csv"
        rows = [
            _row("org/huge-a", parameters=200),
            _row("org/huge-b", parameters=300),
        ]
        result = _filter(rows, max_params=100)
        today = date.today()

        with CsvResultSink(path=csv_path) as sink:
            written = write_skipped_rows(
                sink, result.skipped, snapshot_date=today, verbose=False
            )

        assert written == 2
        text = csv_path.read_text()
        assert "org/huge-a" in text and "org/huge-b" in text
        assert FAILURE_CATEGORY_MODEL_TOO_LARGE in text

    def test_field_mapping_matches_the_skip_writer_contract(self, tmp_path) -> None:
        """Pin the fields written for an oversized model."""
        import csv as _csv

        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
        from tests.spyre.weekly_generation.skip_writer import write_skipped_rows

        csv_path = tmp_path / "out.csv"
        today = date.today()
        result = _filter(
            [
                _row(
                    "org/huge",
                    downloads=42,
                    parameters=101,
                    model_type="mistral",
                    architectures="MistralForCausalLM",
                    config_class="MistralConfig",
                )
            ],
            max_params=100,
        )
        with CsvResultSink(path=csv_path) as sink:
            write_skipped_rows(sink, result.skipped, snapshot_date=today, verbose=False)

        written_row = next(iter(_csv.DictReader(csv_path.open())))
        assert written_row["model_name"] == "org/huge"
        assert written_row["config_class"] == "MistralConfig"
        assert written_row["adapter_name"] == ""
        assert written_row["added_date"] == ""
        assert written_row["snapshot_date"] == str(today)
        assert written_row["verified_on_cpu"] == "False"
        assert written_row["verified_on_gpu"] == "False"
        assert written_row["verified_on_spyre"] == "False"
        assert written_row["num_downloads"] == "42"
        assert written_row["family"] == "mistral"
        assert written_row["architecture"] == "MistralForCausalLM"
        assert written_row["parameters_number"] == "101"
        assert written_row["failure_category"] == FAILURE_CATEGORY_MODEL_TOO_LARGE
        assert written_row["error"] == ""

    def test_empty_skipped_list_writes_nothing(self, tmp_path) -> None:
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
        from tests.spyre.weekly_generation.skip_writer import write_skipped_rows

        csv_path = tmp_path / "out.csv"
        with CsvResultSink(path=csv_path) as sink:
            assert write_skipped_rows(sink, [], snapshot_date=date.today()) == 0


@requires_sink
class TestFetchAndFilter:
    """The shared entry point: fetch, filter, record verdicts, return the rest.

    Both producers go through this, so the ownership contract it keeps matters:
    it must write the terminal rows and must NOT close the sink, because
    ``weekly_test.main`` hands in the sink it uses for the whole run and keeps
    writing evaluation results to it afterwards.
    """

    @pytest.fixture
    def _stub_fetcher(self, monkeypatch):
        """Replace the Hub fetchers so no network call happens.

        Every source must be stubbed: ``fetch_and_filter`` reads both top-K
        rankings, the curated lists *and* the model registry, so leaving the
        by-name sources live would let these tests reach the Hub (and make them
        depend on whatever ids the checked-in files happen to hold).

        The fake ranked fetcher returns the same rows for both rankings, so the
        cross-ranking dedup is exercised by every test that uses this fixture.
        """
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher

        rows = [
            _row("org/keep"),
            _row("org/moe", is_moe=True),
            _row("org/keep-too"),
        ]

        def _fake(limit: int, **_kw) -> list[dict]:
            # Fresh dicts per call, and one carrying the non-serializable
            # model_info the real fetcher attaches, so the pop is exercised.
            out = [dict(r) for r in rows]
            out[0]["model_info"] = object()
            return out[:limit]

        monkeypatch.setattr(
            model_fetcher,
            "all_fetchers",
            {ModelType.GENERATIVE: _fake, ModelType.EMBEDDING: _fake},
        )
        monkeypatch.setattr(
            model_fetcher,
            "all_curated_loaders",
            {ModelType.GENERATIVE: lambda: [], ModelType.EMBEDDING: lambda: []},
        )
        monkeypatch.setattr(
            model_fetcher,
            "all_registry_paths",
            {ModelType.GENERATIVE: [], ModelType.EMBEDDING: []},
        )
        return rows

    def test_keeps_survivors_records_verdicts_and_leaves_sink_open(
        self, tmp_path, _stub_fetcher
    ) -> None:
        import csv as _csv

        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        path = tmp_path / "out.csv"
        today = date.today()
        sink = CsvResultSink(path=path)

        kept = fetch_and_filter(
            model_type=ModelType.GENERATIVE,
            snapshot_date=today,
            top_k_downloads=10,
            top_k_trending=10,
            sink=sink,
            max_params=MAX_NUMBER_PARAMS,
        )

        # MoE classification happens in the worker, so all three are evaluated.
        assert [r["model_id"] for r in kept] == [
            "org/keep",
            "org/moe",
            "org/keep-too",
        ]

        # The sink must still be writable — main() writes every evaluation
        # result through this same object after fetch_and_filter returns.
        with sink:
            sink.add_entry(
                model_name="org/keep",
                config_class="LlamaConfig",
                adapter_name="hf_llama",
                added_date=None,
                snapshot_date=today,
                verified_on_cpu=True,
                verified_on_gpu=False,
                verified_on_spyre=True,
                curated=False,
                num_downloads=100,
                family="llama",
                architecture="LlamaForCausalLM",
                parameters_number=1,
                failure_category=None,
                error=None,
            )

        written = list(_csv.DictReader(path.open()))
        assert [r["model_name"] for r in written] == ["org/keep"]

    def test_curated_models_are_merged_ahead_of_fetched_and_flagged(
        self, tmp_path, monkeypatch, _stub_fetcher
    ) -> None:
        """Curated ids join the scan, lead the list, and carry curated=True.

        The duplicate is the point: 'org/keep' is in both sources, and the curated
        copy must win so the row written to the DB reports curated=True rather than
        the False the top-K fetcher stamps on.
        """
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        def _fake_curated(model_type, **_kw) -> list[dict]:
            return [_row("org/curated", curated=True), _row("org/keep", curated=True)]

        monkeypatch.setattr(model_fetcher, "load_by_name", _fake_curated)

        with CsvResultSink(path=tmp_path / "c.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        by_id = {r["model_id"]: r for r in kept}
        # Curated first, then the fetched survivors, with no duplicate of org/keep.
        assert [r["model_id"] for r in kept] == [
            "org/curated",
            "org/keep",
            "org/moe",
            "org/keep-too",
        ]
        assert by_id["org/curated"]["curated"] is True
        assert by_id["org/keep"]["curated"] is True  # curated copy won the dedup
        assert by_id["org/keep-too"]["curated"] is False

    def test_curated_moe_is_kept_for_worker_classification(
        self, tmp_path, monkeypatch, _stub_fetcher
    ) -> None:
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        def _fake_curated(model_type, **_kw) -> list[dict]:
            return [_row("org/curated-moe", is_moe=True, curated=True)]

        monkeypatch.setattr(model_fetcher, "load_by_name", _fake_curated)

        with CsvResultSink(path=tmp_path / "s.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        by_id = {row["model_id"]: row for row in kept}
        assert by_id["org/curated-moe"]["curated"] is True
        assert by_id["org/moe"]["curated"] is False

    def test_drops_the_unserializable_model_info_field(
        self, tmp_path, _stub_fetcher
    ) -> None:
        """Shards are JSON-dumped, and ModelInfo would break that dump."""
        import json

        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        with CsvResultSink(path=tmp_path / "o.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )
        assert all("model_info" not in r for r in kept)
        json.dumps(kept)  # must not raise

    def test_only_terminal_verdicts_get_a_row(self, tmp_path, _stub_fetcher) -> None:
        """Models handed on for evaluation are not recorded here.

        Their row comes later, from the evaluation loop, and writing one now would
        double-count them.
        """
        import csv as _csv

        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        path = tmp_path / "o.csv"
        with CsvResultSink(path=path) as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        assert [r["model_id"] for r in kept] == [
            "org/keep",
            "org/moe",
            "org/keep-too",
        ]
        assert list(_csv.DictReader(path.open())) == []

    def test_max_params_is_honoured(self, tmp_path, _stub_fetcher) -> None:
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        with CsvResultSink(path=tmp_path / "o.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=1,  # every stub row is 1e9 params
            )
        assert kept == []

    def test_rankings_are_merged_downloads_first_then_trending(
        self, tmp_path, monkeypatch, _stub_fetcher
    ) -> None:
        """Both rankings are fetched, deduped, and downloads-ranked rows lead."""
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        calls: list[tuple[str, int]] = []

        def _fake(limit: int, ranking: str, **_kw: object) -> list[dict]:
            calls.append((ranking, limit))
            by_ranking: dict[str, list[dict]] = {
                "downloads": [_row("org/popular"), _row("org/both")],
                "trending_score": [_row("org/new-hot"), _row("org/both")],
            }
            return [dict(r) for r in by_ranking[ranking]]

        monkeypatch.setattr(
            model_fetcher,
            "all_fetchers",
            {ModelType.GENERATIVE: _fake, ModelType.EMBEDDING: _fake},
        )

        with CsvResultSink(path=tmp_path / "r.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=7,
                top_k_trending=3,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        assert sorted(calls) == [("downloads", 7), ("trending_score", 3)]
        assert [r["model_id"] for r in kept] == [
            "org/popular",
            "org/both",
            "org/new-hot",
        ]
        assert all(r["curated"] is False for r in kept)

    def test_zero_top_k_skips_that_ranking(
        self, tmp_path, monkeypatch, _stub_fetcher
    ) -> None:
        """A zero count must not reach the Hub at all (Makefile passes 0)."""
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        rankings: list[str] = []

        def _fake(limit: int, ranking: str, **_kw: object) -> list[dict]:
            rankings.append(ranking)
            return [_row(f"org/{ranking}")]

        monkeypatch.setattr(
            model_fetcher,
            "all_fetchers",
            {ModelType.GENERATIVE: _fake, ModelType.EMBEDDING: _fake},
        )

        with CsvResultSink(path=tmp_path / "z.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.EMBEDDING,
                snapshot_date=date.today(),
                top_k_downloads=5,
                top_k_trending=0,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        assert rankings == ["downloads"]
        assert [r["model_id"] for r in kept] == ["org/downloads"]

    def test_registry_paths_join_the_by_name_set_after_curated(
        self, tmp_path, monkeypatch, _stub_fetcher
    ) -> None:
        """Registry ids are resolved with the curated ones, deduped, curated=True.

        'org/keep' is registered *and* top-K ranked: the by-name copy must win.
        'org/curated' is in both by-name sources and must be resolved once.
        """
        import tests.spyre.weekly_generation.model_fetcher as model_fetcher
        from tests.spyre.weekly_generation.model_prefilter import fetch_and_filter
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        resolved: list[list[str]] = []

        def _fake_metadata(model_ids: list[str], **_kw: object) -> list[dict]:
            resolved.append(list(model_ids))
            return [_row(mid) for mid in model_ids]

        monkeypatch.setattr(
            model_fetcher,
            "all_curated_loaders",
            {
                ModelType.GENERATIVE: lambda: ["org/curated"],
                ModelType.EMBEDDING: lambda: [],
            },
        )
        monkeypatch.setattr(
            model_fetcher,
            "all_registry_paths",
            {
                ModelType.GENERATIVE: ["org/curated", "org/registered", "org/keep"],
                ModelType.EMBEDDING: [],
            },
        )
        monkeypatch.setattr(
            model_fetcher,
            "all_metadata_fetchers",
            {ModelType.GENERATIVE: _fake_metadata, ModelType.EMBEDDING: _fake_metadata},
        )

        with CsvResultSink(path=tmp_path / "g.csv") as sink:
            kept = fetch_and_filter(
                model_type=ModelType.GENERATIVE,
                snapshot_date=date.today(),
                top_k_downloads=10,
                top_k_trending=10,
                sink=sink,
                max_params=MAX_NUMBER_PARAMS,
            )

        assert resolved == [["org/curated", "org/registered", "org/keep"]]
        assert [r["model_id"] for r in kept] == [
            "org/curated",
            "org/registered",
            "org/keep",
            "org/moe",
            "org/keep-too",
        ]
        curated_flags: dict[str, bool] = {r["model_id"]: r["curated"] for r in kept}
        assert curated_flags == {
            "org/curated": True,
            "org/registered": True,
            "org/keep": True,
            "org/moe": False,
            "org/keep-too": False,
        }


class TestCuratedKeeperWiring:
    """The curated catalogs must bypass the ranked scan's keep predicate.

    A curated id was requested by name, so gates meant for ranking noise (gated
    repos, missing embedding signal, remote code) must not silently drop it. This
    was regressed once by routing curated ids through the ranked wrappers, which
    swallowed a gated model with no warning and no DB row — hence a test that
    pins the wiring rather than trusting the call sites to stay correct.

    Asserted structurally: the real gates need network calls, so checking *which*
    predicate each entry point injects is both faster and the actual contract.
    """

    def test_curated_entry_points_inject_keep_all(self) -> None:
        import utils.fetch_top_embedding_models as fe
        import utils.fetch_top_generative_models as fg
        from utils.fetch_curated_models_metadata import keep_all

        captured: dict[str, object] = {}

        for mod, fn in (
            (fg, fg.fetch_curated_generative_models_metadata),
            (fe, fe.fetch_curated_embedding_models_metadata),
        ):
            name = (
                "_fetch_generative_models" if mod is fg else "_fetch_embedding_models"
            )
            original = getattr(mod, name)
            try:
                setattr(
                    mod,
                    name,
                    lambda *, keeper, **_kw: captured.__setitem__(mod.__name__, keeper),
                )
                fn(model_ids=["org/whatever"])
            finally:
                setattr(mod, name, original)

        assert captured[fg.__name__] is keep_all
        assert captured[fe.__name__] is keep_all

    def test_keep_all_accepts_what_the_ranked_predicate_rejects(self) -> None:
        """keep_all is unconditional — no ModelInfo attribute can turn it False."""
        from utils.fetch_curated_models_metadata import keep_all

        class _Gated:
            id = "org/gated"
            gated = "manual"
            config: dict = {}
            library_name = None
            tags: list[str] = []

        assert keep_all(_Gated(), False) == (True, "")
        assert keep_all(None, "tok") == (True, "")

    def test_ranked_entry_points_still_filter(self) -> None:
        """The bypass must not leak into the top-K scan it was carved out of."""
        import utils.fetch_top_embedding_models as fe
        import utils.fetch_top_generative_models as fg
        from utils.fetch_curated_models_metadata import keep_all

        captured: dict[str, object] = {}

        for mod, fn in (
            (fg, fg.fetch_top_generative_models),
            (fe, fe.fetch_top_embedding_models),
        ):
            name = (
                "_fetch_generative_models" if mod is fg else "_fetch_embedding_models"
            )
            original = getattr(mod, name)
            try:
                setattr(
                    mod,
                    name,
                    lambda *, keeper, **_kw: captured.__setitem__(mod.__name__, keeper),
                )
                fn(limit=1)
            finally:
                setattr(mod, name, original)

        assert captured[fg.__name__] is fg.keep
        assert captured[fe.__name__] is fe.keep
        assert captured[fg.__name__] is not keep_all
        assert captured[fe.__name__] is not keep_all

    @pytest.mark.parametrize("ranking", ["downloads", "trending_score"])
    def test_ranked_entry_points_sort_the_hub_by_the_requested_ranking(
        self, ranking: str
    ) -> None:
        """The ranking must reach list_models' ``sort`` for every pipeline tag."""
        import utils.fetch_top_embedding_models as fe
        import utils.fetch_top_generative_models as fg

        class _Api:
            def __init__(self) -> None:
                self.sorts: list[str] = []

            def list_models(self, *, sort: str, **_kw: object) -> list[object]:
                self.sorts.append(sort)
                return []

        for mod in (fg, fe):
            api = _Api()
            mod._create_fetch(ranking)(api, 10)
            assert api.sorts and set(api.sorts) == {ranking}


def _fake_sink_cls() -> type[ResultSink]:
    """Build a minimal concrete ResultSink subclass, importing the base lazily.

    ``add_entry``'s behaviour lives entirely in the base class, so testing it
    needs a sink, not a *storage backend*. This fake records the ``_insert_entry``
    calls it receives, which is exactly what the base class's contract is about,
    and defining it inside a function keeps ``result_sink`` out of this module's
    import-time dependencies.
    """
    from tests.spyre.weekly_generation.sink.result_sink import ResultSink

    class _FakeSink(ResultSink):
        def __init__(self) -> None:
            self.written: list[str] = []

        def _insert_entry(self, *, model_name: str, **_rest: object) -> None:
            self.written.append(model_name)

        def get_models_at_snapshot_date(self, *, snapshot_date: date) -> set[str]:
            raise AssertionError("Writing a result must not query existing models")

    return _FakeSink


def _add(sink, name: str) -> bool:
    return sink.add_entry(
        model_name=name,
        config_class="LlamaConfig",
        adapter_name="hf_llama",
        added_date=None,
        snapshot_date=date.today(),
        verified_on_cpu=True,
        verified_on_gpu=False,
        verified_on_spyre=True,
        curated=False,
        num_downloads=1,
        family="llama",
        architecture="LlamaForCausalLM",
        parameters_number=1,
        failure_category=None,
        error=None,
    )


@requires_sink
class TestAddEntryAlwaysWrites:
    """add_entry records every row it is handed.

    Which models to evaluate is decided upstream, in ``model_prefilter``, so a row
    reaching add_entry is one the caller already decided to record. Filtering here
    would silently drop results a run was asked to produce, leaving its row count
    lower than its input with no accounting.
    """

    @pytest.fixture(autouse=True)
    def _bind(self):
        self.FakeSink = _fake_sink_cls()

    def test_writes_the_row_it_is_handed(self) -> None:
        sink = self.FakeSink()
        _add(sink, "org/fresh")
        assert sink.written == ["org/fresh"]

    def test_repeated_writes_of_the_same_model_all_land(self) -> None:
        """One row per call, so a run's count matches the models it handled."""
        sink = self.FakeSink()
        _add(sink, "org/dup")
        _add(sink, "org/dup")
        assert sink.written == ["org/dup", "org/dup"]

    def test_the_abc_exposes_no_filtering_hook(self) -> None:
        """A sink decides nothing about which models to run."""
        sink = self.FakeSink()
        assert not hasattr(sink, "should_insert_row")

    def test_empty_model_name_is_still_rejected(self) -> None:
        sink = self.FakeSink()
        with pytest.raises(ValueError, match="model_name"):
            _add(sink, "   ")


@requires_sink
class TestSinkConstructors:
    """Pin each sink's constructor signature and where it is imported from.

    The sinks moved out of ``result_sink`` into the ``sink`` package, and the
    ClickHouse sink's first parameter was renamed from ``embedding_generative``
    to ``model_type`` (now a ``ModelType``, not a parallel enum). Both are
    load-bearing for ``sink_factory``, which passes them by keyword.
    """

    @pytest.mark.parametrize(
        "module_path, cls_name, expected_positional",
        [
            (
                "tests.spyre.weekly_generation.sink.csv_sink",
                "CsvResultSink",
                ["path"],
            ),
            (
                "tests.spyre.weekly_generation.sink.clickhouse_sink",
                "ClickHouseResultSink",
                ["model_type", "model_list_file"],
            ),
        ],
    )
    def test_constructor_signatures(
        self, module_path: str, cls_name: str, expected_positional: list[str]
    ) -> None:
        """No stray keyword-only params, and the positional order is unchanged."""
        import importlib

        module = importlib.import_module(module_path)
        params = inspect.signature(getattr(module, cls_name).__init__).parameters
        positional = [
            name
            for name, p in params.items()
            if name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        assert positional == expected_positional
        assert [p for p in params.values() if p.kind is p.KEYWORD_ONLY] == []

    def test_sinks_are_no_longer_exported_from_result_sink(self) -> None:
        """result_sink holds only the ABC now; the factory is the way in."""
        import tests.spyre.weekly_generation.sink.result_sink as rs

        assert not hasattr(rs, "CsvResultSink")
        assert not hasattr(rs, "ClickHouseResultSink")

    def test_both_sinks_implement_the_abc(self) -> None:
        from tests.spyre.weekly_generation.sink.clickhouse_sink import (
            ClickHouseResultSink,
        )
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
        from tests.spyre.weekly_generation.sink.result_sink import ResultSink

        assert issubclass(CsvResultSink, ResultSink)
        assert issubclass(ClickHouseResultSink, ResultSink)


@requires_sink
class TestSinkFactory:
    """``create_sink`` picks the backend and, for CSV, the per-model-type path."""

    def test_write_to_csv_yields_a_csv_sink_with_a_suffixed_path(
        self, tmp_path
    ) -> None:
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink
        from tests.spyre.weekly_generation.sink.sink_factory import create_sink

        base = tmp_path / "verdicts.csv"
        with create_sink(
            model_type=ModelType.EMBEDDING,
            write_to_csv=base,
        ) as sink:
            assert isinstance(sink, CsvResultSink)

        # One file per model type, since a single run can cover both — and named
        # from the enum's *value*, not "verdicts-ModelType.EMBEDDING.csv".
        assert (tmp_path / "verdicts-embedding.csv").exists()
        assert not base.exists()

    def test_csv_path_for_matches_the_file_the_sink_creates(self, tmp_path) -> None:
        """The helper weekly_test logs from must agree with what got written.

        ``main`` reports its output path via ``csv_path_for`` while the sink was
        built by ``create_sink``; if the two computed the name separately they
        could drift, and the run would name a file that does not exist.
        """
        from tests.spyre.weekly_generation.sink.sink_factory import (
            create_sink,
            csv_path_for,
        )

        base = tmp_path / "results.csv"
        expected = csv_path_for(base, ModelType.GENERATIVE)
        with create_sink(
            model_type=ModelType.GENERATIVE,
            write_to_csv=base,
        ):
            pass
        assert expected.exists()
        assert expected.name == "results-generative.csv"

    def test_each_model_type_gets_its_own_file(self, tmp_path) -> None:
        from tests.spyre.weekly_generation.sink.sink_factory import create_sink

        base = tmp_path / "v.csv"
        for model_type in ModelType:
            with create_sink(
                model_type=model_type,
                write_to_csv=base,
            ):
                pass
        assert {p.name for p in tmp_path.iterdir()} == {
            "v-generative.csv",
            "v-embedding.csv",
            "v-vision.csv",
        }

    def test_no_csv_path_builds_the_clickhouse_sink(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without --write-to-csv the factory must reach for ClickHouse.

        The constructor is stubbed out: instantiating the real one would connect
        and create its table, and what is under test is the branch, not the
        driver. Patched on ``clickhouse_sink`` rather than on the factory,
        because the factory imports it lazily inside the function body — see
        ``test_csv_branch_runs_with_no_clickhouse_driver_installed`` for why.
        """
        import tests.spyre.weekly_generation.sink.clickhouse_sink as ch_module
        from tests.spyre.weekly_generation.sink.sink_factory import create_sink

        seen: dict = {}

        class _FakeClickHouseSink:
            def __init__(
                self, *, model_type: ModelType, model_list_file: str | None = None
            ) -> None:
                seen["model_type"] = model_type

        monkeypatch.setattr(ch_module, "ClickHouseResultSink", _FakeClickHouseSink)
        sink = create_sink(model_type=ModelType.GENERATIVE, write_to_csv=None)
        assert isinstance(sink, _FakeClickHouseSink)
        assert seen == {"model_type": ModelType.GENERATIVE}

    def test_csv_branch_does_not_connect_to_clickhouse(
        self, tmp_path, monkeypatch
    ) -> None:
        """--write-to-csv must not open a DB connection.

        ``get_client`` is the only thing that reaches the network, so binding it
        to a raiser is the check that matters: the CSV branch must complete
        without it.
        """
        import tests.spyre.weekly_generation.clickhouse_db as db
        from tests.spyre.weekly_generation.sink.sink_factory import create_sink

        def _boom(*_a, **_k):
            raise AssertionError("--write-to-csv must not connect to ClickHouse")

        monkeypatch.setattr(db, "get_client", _boom)

        with create_sink(
            model_type=ModelType.GENERATIVE,
            write_to_csv=tmp_path / "v.csv",
        ) as sink:
            _add(sink, "org/x")
        assert (tmp_path / "v-generative.csv").exists()

    def test_csv_branch_runs_with_no_clickhouse_driver_installed(
        self, tmp_path
    ) -> None:
        """--write-to-csv must work on a host with neither the driver nor dotenv.

        That is the whole point of the flag, and it is easy to lose: taking
        ``TABLE_COLUMNS`` from ``clickhouse_db`` instead of ``table_schema``, or
        hoisting the ClickHouseResultSink import to ``sink_factory``'s module
        scope, would each reintroduce the dependency.

        Runs in a subprocess with both modules blocked at the finder level.
        In-process patching cannot test this — ``sink_factory`` and its imports
        are already in ``sys.modules`` by then, so blocking them later proves
        nothing.
        """
        import subprocess
        import sys
        import textwrap

        program = textwrap.dedent("""
            import sys

            BLOCKED = ("clickhouse_connect", "dotenv")

            class _Blocker:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] in BLOCKED:
                        raise ModuleNotFoundError(f"No module named {name!r}")
                    return None

            sys.meta_path.insert(0, _Blocker())

            from datetime import date
            from pathlib import Path

            from tests.spyre.weekly_generation.model_type import ModelType
            from tests.spyre.weekly_generation.sink.sink_factory import create_sink

            with create_sink(
                model_type=ModelType.GENERATIVE,
                write_to_csv=Path(sys.argv[1]) / "v.csv",
            ) as sink:
                sink.add_entry(
                    model_name="org/x", config_class="LlamaConfig",
                    adapter_name="hf_llama", added_date=None,
                    snapshot_date=date.today(), verified_on_cpu=True,
                    verified_on_gpu=False, verified_on_spyre=True,
                    curated=False, num_downloads=1, family="llama",
                    architecture="LlamaForCausalLM", parameters_number=1,
                    failure_category=None, error=None,
                )
            print("OK")
            """)
        proc = subprocess.run(
            [sys.executable, "-c", program, str(tmp_path)],
            capture_output=True,
            text=True,
            cwd=_REPO_ROOT,
        )
        assert (
            proc.returncode == 0
        ), f"CSV branch failed without the driver installed:\n{proc.stderr}"
        assert "OK" in proc.stdout
        written = (tmp_path / "v-generative.csv").read_text()
        assert "model_name" in written and "org/x" in written


@requires_sink
class TestCsvSinkIsWriteOnly:
    """The CSV sink writes one run to a new file and never reads one back."""

    def test_refuses_a_non_empty_existing_file(self, tmp_path) -> None:
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        existing = tmp_path / "already.csv"
        existing.write_text("model_name\norg/x\n")
        with pytest.raises(FileExistsError, match="already exists"):
            CsvResultSink(path=existing)

    def test_accepts_an_empty_existing_file(self, tmp_path) -> None:
        """A zero-byte file is not a previous run's results."""
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        empty = tmp_path / "empty.csv"
        empty.touch()
        sink = CsvResultSink(path=empty)
        sink.close()
        assert "model_name" in empty.read_text()

    def test_creates_parent_directories(self, tmp_path) -> None:
        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        sink = CsvResultSink(path=tmp_path / "a" / "b" / "out.csv")
        sink.close()
        assert (tmp_path / "a" / "b" / "out.csv").exists()

    def test_writes_every_row_including_repeats(self, tmp_path) -> None:
        import csv as _csv

        from tests.spyre.weekly_generation.sink.csv_sink import CsvResultSink

        path = tmp_path / "o.csv"
        sink = CsvResultSink(path=path)
        _add(sink, "org/x")
        _add(sink, "org/x")
        sink.close()
        assert len(list(_csv.DictReader(path.open()))) == 2


class TestCatalogMaxWorkers:
    """build_catalog's thread count: default 8, overridable, validated."""

    def test_default_is_8(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from utils.hf_model_catalog import catalog_max_workers

        monkeypatch.delenv("HF_CATALOG_MAX_WORKERS", raising=False)
        assert catalog_max_workers() == 8

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from utils.hf_model_catalog import catalog_max_workers

        monkeypatch.setenv("HF_CATALOG_MAX_WORKERS", "4")
        assert catalog_max_workers() == 4

    @pytest.mark.parametrize("raw", ["0", "-2", "many"])
    def test_invalid_values_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        from utils.hf_model_catalog import catalog_max_workers

        monkeypatch.setenv("HF_CATALOG_MAX_WORKERS", raw)
        with pytest.raises(ValueError, match="HF_CATALOG_MAX_WORKERS"):
            catalog_max_workers()
