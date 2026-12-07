import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import hot_models
import httpx
from model_profiles import describe_model
from wiki_publish import WIKI_COLUMNS, render_wiki_page

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def metadata(model_id="publisher/model", **overrides):
    return {
        "id": model_id,
        "author": model_id.split("/", 1)[0],
        "createdAt": (NOW - timedelta(days=2)).isoformat(),
        "likes": 100,
        "downloads": 1000,
        "trendingScore": 10.0,
        "pipeline_tag": "text-generation",
        "tags": [],
        **overrides,
    }


def saved_report(count=30):
    models = {
        model_id: hot_models.Model.from_api(metadata(model_id, likes=index + 1))
        for index in range(count)
        for model_id in [f"publisher/model-{index:02d}"]
    }
    lineage, warnings = hot_models.resolve_lineage(models)
    rows = hot_models.rank_rows(hot_models.root_rows(models, lineage, NOW, 30))
    for row in rows:
        row.update(
            describe_model(
                metadata(row["model_id"], safetensors={"total": 7_500_000_000})
            )
        )
        row["derivative_scan_incomplete"] = False
    return {
        "generated_at": NOW.isoformat(),
        "profile_enriched_at": NOW.isoformat(),
        "last_executed_at": NOW.isoformat(),
        "parameters": {"top": 10, "recent_derivative_window_days": 30},
        "caveats": [],
        "warnings": warnings,
        "all_ranked_models": rows,
        "top_models": rows[:10],
    }


class HotModelsTests(unittest.TestCase):
    def setUp(self):
        publishing = patch.object(
            hot_models,
            "publish_wiki",
            side_effect=AssertionError("Unexpected wiki publication"),
        )
        publishing.start()
        self.addCleanup(publishing.stop)

    def test_argument_defaults_and_custom_count(self):
        self.assertEqual(hot_models.arguments([]).top, 20)
        self.assertEqual(hot_models.arguments([]).output_dir, Path.cwd())
        self.assertEqual(hot_models.arguments(["--top", "7"]).top, 7)
        self.assertEqual(
            hot_models.arguments(["--top", "50", "--ecosystem-candidates", "50"]).top,
            50,
        )

    def test_invalid_counts_are_rejected(self):
        for value in ("0", "-1", "not-a-number", "41"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    hot_models.arguments(["--top", value])
                self.assertEqual(raised.exception.code, 2)

    def test_preference_order_preserves_popularity(self):
        rows = [
            {
                "model_id": "org/audio",
                "score": 99,
                "family_trending_score": 1,
                "model_type": "generative",
                "specialization": "audio generation",
            },
            {
                "model_id": "org/embedding",
                "score": 80,
                "family_trending_score": 1,
                "model_type": "embedding",
                "specialization": "retrieval",
            },
            {
                "model_id": "org/coding",
                "score": 70,
                "family_trending_score": 1,
                "model_type": "generative",
                "specialization": "coding/agentic",
            },
            {
                "model_id": "org/general",
                "score": 20,
                "family_trending_score": 1,
                "model_type": "generative",
                "specialization": "general-purpose",
                "input_modalities": ["text", "vision", "audio"],
            },
        ]
        report = {"all_ranked_models": rows, "parameters": {"top": 4}, "caveats": []}
        original_scores = {row["model_id"]: row["score"] for row in rows}
        hot_models.apply_preferences(report, "general-first")
        self.assertEqual([row["preference_tier"] for row in rows], [0, 1, 2, 3])
        self.assertEqual([row["popularity_rank"] for row in rows], [4, 3, 2, 1])
        self.assertEqual(
            {row["model_id"]: row["score"] for row in rows}, original_scores
        )
        hot_models.apply_preferences(report, "popularity")
        self.assertEqual([row["score"] for row in rows], [99, 80, 70, 20])

    def test_transitive_derivatives_strengthen_the_base(self):
        base = hot_models.Model.from_api(metadata())
        child = hot_models.Model.from_api(
            metadata(
                "external/finetune",
                cardData={
                    "base_model": base.model_id,
                    "base_model_relation": "finetune",
                },
            )
        )
        grandchild = hot_models.Model.from_api(
            metadata(
                "another/quantized",
                tags=["gguf"],
                cardData={"base_model": child.model_id},
                trendingScore=100,
            )
        )
        models = {model.model_id: model for model in (base, child, grandchild)}
        lineage, warnings = hot_models.resolve_lineage(models)
        self.assertFalse(warnings)
        self.assertEqual(lineage[grandchild.model_id], frozenset({base.model_id}))
        rows = hot_models.root_rows(models, lineage, NOW, 30)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["derived_models_observed"], 2)
        self.assertEqual(rows[0]["recent_external_authors_observed"], 2)
        self.assertEqual(rows[0]["family_trending_score"], 90)
        self.assertAlmostEqual(rows[0]["weighted_downloads_30d"], 2350)
        self.assertGreater(rows[0]["ecosystem_raw"], 0)

    def test_same_publisher_derivatives_do_not_count_as_external_adoption(self):
        base = hot_models.Model.from_api(metadata())
        child = hot_models.Model.from_api(
            metadata("publisher/variant", cardData={"base_model": base.model_id})
        )
        models = {model.model_id: model for model in (base, child)}
        lineage, _ = hot_models.resolve_lineage(models)
        row = hot_models.root_rows(models, lineage, NOW, 30)[0]
        self.assertEqual(row["derived_models_observed"], 1)
        self.assertEqual(row["recent_external_authors_observed"], 0)
        self.assertEqual(row["ecosystem_raw"], 0)

    def test_merge_download_credit_is_split_between_roots(self):
        first = hot_models.Model.from_api(metadata("publisher/first"))
        second = hot_models.Model.from_api(metadata("publisher/second"))
        merged = hot_models.Model.from_api(
            metadata(
                "external/merged",
                cardData={
                    "base_model": [first.model_id, second.model_id],
                    "base_model_relation": "merge",
                },
            )
        )
        models = {model.model_id: model for model in (first, second, merged)}
        lineage, _ = hot_models.resolve_lineage(models)
        rows = hot_models.root_rows(models, lineage, NOW, 30)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["weighted_downloads_30d"], 1250)

    def test_markdown_schema_and_integer_sizes(self):
        report = saved_report(3)
        report["parameters"]["top"] = 3
        report["all_ranked_models"][1]["parameters_b"] = None
        report["all_ranked_models"][2]["parameters_b"] = 763.2053
        hot_models.apply_preferences(report, "general-first")
        with tempfile.TemporaryDirectory() as directory:
            hot_models.write_report(report, Path(directory))
            markdown = (Path(directory) / "Model-Radar.md").read_text()
            self.assertFalse((Path(directory) / "latest.csv").exists())
        self.assertEqual(
            [field for _, field in WIKI_COLUMNS[:4]],
            ["model_id", "model_type", "specialization", "parameters_b"],
        )
        self.assertEqual(
            [field for _, field in WIKI_COLUMNS[-5:]],
            [
                "rank",
                "popularity_rank",
                "preference_group",
                "preference_tier",
                "preference_reason",
            ],
        )
        rows = [line for line in markdown.splitlines() if line.startswith("| [")]
        self.assertEqual(len(rows), 3)
        self.assertEqual({line.split(" | ")[3] for line in rows}, {"8", "—", "763"})
        self.assertTrue(all("](https://huggingface.co/" in line for line in rows))

    def test_saved_reranking_respects_top_and_current_directory_without_network(self):
        original = saved_report()
        original_by_id = {row["model_id"]: row for row in original["all_ranked_models"]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "source.json"
            source.write_text(json.dumps(original))
            for count in (None, 7, 20, 30):
                with self.subTest(count=count):
                    options = [
                        "--no-publish",
                        "--rerank-existing",
                        str(source),
                        "--cache-dir",
                        str(output / ".cache"),
                    ]
                    if count is not None:
                        options.extend(["--top", str(count)])
                    expected = count if count is not None else 20
                    with (
                        patch.object(Path, "cwd", return_value=output),
                        patch.object(
                            httpx.Client,
                            "send",
                            side_effect=AssertionError("Unexpected HTTP request"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(hot_models.main(options), 0)
                    report = json.loads((output / "latest.json").read_text())
                    self.assertEqual(report["parameters"]["top"], expected)
                    self.assertEqual(len(report["top_models"]), expected)
                    self.assertEqual(report["generated_at"], original["generated_at"])
                    self.assertEqual(
                        report["profile_enriched_at"], original["profile_enriched_at"]
                    )
                    rows = [
                        line
                        for line in (output / "Model-Radar.md").read_text().splitlines()
                        if line.startswith("| [")
                    ]
                    self.assertEqual(len(rows), expected)
                    self.assertEqual(
                        [
                            line.split("](https://huggingface.co/", 1)[1].split(")", 1)[
                                0
                            ]
                            for line in rows
                        ],
                        [row["model_id"] for row in report["top_models"]],
                    )
                    for row in report["all_ranked_models"]:
                        previous = original_by_id[row["model_id"]]
                        for field in (
                            "score",
                            "score_breakdown",
                            "base_likes",
                            "base_downloads_30d",
                            "family_trending_score",
                            "derived_models_observed",
                        ):
                            self.assertEqual(row[field], previous[field])

    def test_fresh_and_enriched_reports_respect_top(self):
        original = saved_report()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "source.json"
            source.write_text(json.dumps(original))
            for mode in ("fresh", "enrich"):
                with self.subTest(mode=mode):
                    options = [
                        "--no-publish",
                        "--top",
                        "23",
                        "--output-dir",
                        str(output),
                        "--cache-dir",
                        str(output / ".cache"),
                    ]
                    if mode == "enrich":
                        options.extend(["--enrich-existing", str(source)])
                    with (
                        patch.object(
                            hot_models, "collect", return_value=copy.deepcopy(original)
                        ) as collect,
                        patch.object(hot_models, "enrich_report") as enrich,
                        patch.object(
                            httpx.Client,
                            "send",
                            side_effect=AssertionError("Unexpected HTTP request"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(hot_models.main(options), 0)
                    self.assertEqual(collect.call_count, 1 if mode == "fresh" else 0)
                    enrich.assert_called_once()
                    report = json.loads((output / "latest.json").read_text())
                    self.assertEqual(report["parameters"]["top"], 23)
                    self.assertEqual(len(report["top_models"]), 23)

    def test_normal_execution_publishes_the_wiki(self):
        original = saved_report()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "source.json"
            source.write_text(json.dumps(original))
            options = [
                "--rerank-existing",
                str(source),
                "--output-dir",
                str(output),
                "--cache-dir",
                str(output / ".cache"),
            ]
            with (
                patch.object(
                    hot_models,
                    "publish_wiki",
                    return_value="https://github.com/torch-spyre/hf-adapters/wiki/Model-Radar",
                ) as publish,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(hot_models.main(options), 0)
            report = json.loads((output / "latest.json").read_text())
            publish.assert_called_once_with(
                render_wiki_page(report), report["last_executed_at"]
            )
            self.assertIn("**Last execution:**", publish.call_args.args[0])
            self.assertEqual(report["generated_at"], original["generated_at"])

    def test_failed_wiki_publication_returns_failure_and_preserves_preview(self):
        original = saved_report()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "source.json"
            source.write_text(json.dumps(original))
            options = [
                "--rerank-existing",
                str(source),
                "--output-dir",
                str(output),
                "--cache-dir",
                str(output / ".cache"),
            ]
            with (
                patch.object(
                    hot_models,
                    "publish_wiki",
                    side_effect=RuntimeError("Push rejected"),
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertEqual(hot_models.main(options), 1)
            self.assertIn("Push rejected", errors.getvalue())
            self.assertTrue((output / "Model-Radar.md").exists())
            self.assertTrue((output / "latest.json").exists())

    def test_quantized_hub_size_is_retained_with_a_caveat(self):
        profile = describe_model(
            metadata(
                safetensors={"total": 763_205_315_794},
                config={"quantization_config": {"quant_method": "fp8"}},
            )
        )
        self.assertEqual(profile["parameters_b"], 763.2053)
        self.assertEqual(math.floor(profile["parameters_b"] + 0.5), 763)
        self.assertIn("packing/scales", profile["additional_info"])

    def test_publisher_parameter_count_takes_priority(self):
        profile = describe_model(
            metadata(safetensors={"total": 8_000_000_000}),
            "A dense model with 7 billion parameters.",
        )
        self.assertEqual(profile["parameters_b"], 7)
        self.assertEqual(profile["parameter_count_source"], "publisher model card")
        self.assertEqual(profile["architecture"], "dense")

    def test_embedding_vector_types(self):
        for description, expected in (
            ("single-vector embeddings with mean pooling", "single-vector"),
            ("multi-vector embeddings with late interaction", "multi-vector"),
        ):
            with self.subTest(expected=expected):
                profile = describe_model(
                    metadata(pipeline_tag="feature-extraction"), description
                )
                self.assertEqual(profile["model_type"], "embedding")
                self.assertEqual(profile["embedding_vector_type"], expected)

    def test_redirects_outside_hugging_face_are_rejected(self):
        for url in (
            "https://example.com/api/models",
            "http://huggingface.co/api/models",
            "https://huggingface.co.evil.example/api/models",
            "https://huggingface.co/settings/tokens",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                hot_models.HubClient.validate_url(url)

    def test_public_response_cache_avoids_duplicate_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 1)
            response = httpx.Response(
                200, json=[metadata()], request=httpx.Request("GET", hot_models.API_URL)
            )
            try:
                with patch.object(client.http, "get", return_value=response) as request:
                    first = client.get(hot_models.API_URL)
                    second = client.get(hot_models.API_URL)
                self.assertEqual(first, second)
                request.assert_called_once()
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
