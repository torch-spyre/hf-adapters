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
from xml.etree import ElementTree

import hot_models
import httpx
from model_profiles import describe_model, parameter_paragraphs, reported_sizes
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
        "weights": dict(hot_models.WEIGHTS),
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

    def test_model_ignores_null_or_invalid_metadata_collections(self):
        for value in (None, 7, "gguf", {"base_model:org/base": True}):
            with self.subTest(value=value):
                model = hot_models.Model.from_api(
                    metadata(tags=value, baseModels={"models": value})
                )
                self.assertEqual(model.bases, ())
                self.assertEqual(model.relation, "unknown")
        for bases in (["org/base", None, 7], [{"id": "org/base"}, {}]):
            for base_models in (bases, {"models": bases}):
                with self.subTest(base_models=base_models):
                    model = hot_models.Model.from_api(metadata(baseModels=base_models))
                    self.assertEqual(model.bases, ("org/base",))

    def test_profile_ignores_null_or_invalid_tag_collections(self):
        for value in (None, 7, "embedding", {"embedding": True}):
            for overrides in ({"tags": value}, {"cardData": {"tags": value}}):
                with self.subTest(overrides=overrides):
                    profile = describe_model(metadata(**overrides))
                    self.assertEqual(profile["model_type"], "generative")
        profile = describe_model(
            metadata(
                pipeline_tag=None,
                tags=[None, 7],
                cardData={"tags": ["human-pose-estimation", None, 7]},
            )
        )
        self.assertEqual(profile["model_type"], "perception")
        self.assertEqual(profile["input_modalities"], ["vision"])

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
        self.assertEqual([row["preference_tier"] for row in rows], [0, 0, 1, 2])
        self.assertEqual([row["popularity_rank"] for row in rows], [3, 4, 2, 1])
        self.assertEqual(
            [row["model_id"] for row in rows],
            ["org/coding", "org/general", "org/embedding", "org/audio"],
        )
        self.assertEqual(
            [row["preference_group"] for row in rows],
            ["general-purpose", "general-purpose", "other/unknown", "audio"],
        )
        self.assertEqual(rows[0]["specialization"], "coding/agentic")
        self.assertEqual(
            report["ranking_policy"]["groups_by_priority_tier"],
            [
                ["general-purpose"],
                ["other/unknown"],
                ["image", "audio", "video", "medical"],
            ],
        )
        self.assertEqual(
            {row["model_id"]: row["score"] for row in rows}, original_scores
        )
        hot_models.apply_preferences(report, "popularity")
        self.assertEqual([row["score"] for row in rows], [99, 80, 70, 20])

    def test_specialist_task_classes(self):
        for group, tasks in hot_models.SPECIALIST_TASKS.items():
            for task in sorted(tasks):
                with self.subTest(group=group, task=task):
                    tier, actual_group, _ = hot_models.preference_group(
                        {
                            "model_type": "generative",
                            "specialization": "general-purpose",
                            "task": task,
                            "output_modalities": ["text"],
                        }
                    )
                    self.assertEqual((tier, actual_group), (2, group))

    def test_perception_profiles_use_their_media_priority_groups(self):
        for model_id, task, group in (
            ("pyannote/segmentation-3.0", "voice-activity-detection", "audio"),
            ("facebook/sam-3d-body-dinov3", "human-pose-estimation", "image"),
        ):
            for pipeline_tag in (task, None):
                with self.subTest(model_id=model_id, pipeline_tag=pipeline_tag):
                    profile = describe_model(
                        metadata(model_id, pipeline_tag=pipeline_tag, tags=[task])
                    )
                    tier, actual_group, _ = hot_models.preference_group(
                        {**profile, "task": pipeline_tag}
                    )
                    self.assertEqual((tier, actual_group), (2, group))

    def test_specialist_domains_and_mixed_modalities(self):
        cases = [
            ({"specialization": "automatic-speech-recognition"}, "audio"),
            ({"specialization": "vector graphics/SVG"}, "image"),
            ({"specialization": "medical/healthcare"}, "medical"),
            ({"specialization": "video/audio generation"}, "video"),
            ({"specialization": "image-to-image"}, "image"),
            ({"specialization": "video generation"}, "video"),
            ({"specialization": "audio-to-audio"}, "audio"),
            ({"specialization": "music generation"}, "audio"),
            ({"output_modalities": ["vision"]}, "image"),
            ({"output_modalities": ["SVG/code"]}, "image"),
            ({"output_modalities": ["audio", "vision"]}, "audio"),
            ({"output_modalities": ["video", "audio"]}, "video"),
            (
                {"specialization": "medical/healthcare", "task": "image-to-video"},
                "medical",
            ),
        ]
        for overrides, group in cases:
            with self.subTest(overrides=overrides):
                row = {"model_type": "generative", "specialization": "unknown"}
                row.update(overrides)
                tier, actual_group, _ = hot_models.preference_group(row)
                self.assertEqual((tier, actual_group), (2, group))

    def test_multimodal_general_and_coding_models_keep_first_priority(self):
        for specialization in ("general-purpose", "coding/agentic"):
            with self.subTest(specialization=specialization):
                tier, group, _ = hot_models.preference_group(
                    {
                        "model_type": "generative",
                        "specialization": specialization,
                        "task": "any-to-any",
                        "input_modalities": ["text", "vision", "audio", "video"],
                        "output_modalities": ["text", "vision", "audio", "video"],
                    }
                )
                self.assertEqual((tier, group), (0, "general-purpose"))

    def test_specialist_classes_share_priority_and_sort_by_score(self):
        rows = [
            {
                "model_id": f"org/{specialization}",
                "score": score,
                "family_trending_score": 1,
                "model_type": "generative",
                "specialization": specialization,
            }
            for specialization, score in (
                ("image", 40),
                ("audio", 99),
                ("video", 70),
                ("medical", 80),
            )
        ]
        report = {"all_ranked_models": rows, "parameters": {"top": 4}, "caveats": []}
        hot_models.apply_preferences(report, "general-first")
        self.assertEqual([row["preference_tier"] for row in rows], [2, 2, 2, 2])
        self.assertEqual(
            [row["preference_group"] for row in rows],
            ["audio", "medical", "video", "image"],
        )
        self.assertEqual([row["score"] for row in rows], [99, 80, 70, 40])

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

    def test_markdown_schema_and_size_units(self):
        report = saved_report(4)
        report["parameters"]["top"] = 4
        report["all_ranked_models"][1]["parameters_b"] = None
        report["all_ranked_models"][2]["parameters_b"] = 763.2053
        report["all_ranked_models"][3]["parameters_b"] = 2800
        hot_models.apply_preferences(report, "general-first")
        with tempfile.TemporaryDirectory() as directory:
            hot_models.write_report(report, Path(directory))
            markdown = (Path(directory) / "Model-Radar.md").read_text()
            self.assertFalse((Path(directory) / "latest.csv").exists())
        self.assertEqual(
            [field for _, field in WIKI_COLUMNS[:3]],
            ["model_id", "model_type", "parameters_b"],
        )
        self.assertEqual(
            [field for _, field in WIKI_COLUMNS[3:]],
            [
                "architecture_or_vectors",
                "additional_info",
                "ranking_score",
            ],
        )
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        rows = table.findall("./tbody/tr")
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            {row.findall("td")[2].text for row in rows}, {"8B", "—", "763B", "2.8T"}
        )
        self.assertTrue(
            all(
                row.find("./td/a").get("href").startswith("https://huggingface.co/")
                for row in rows
            )
        )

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
                    markup = (output / "Model-Radar.md").read_text()
                    table = ElementTree.fromstring(
                        markup.split("</table>", 1)[0] + "</table>"
                    )
                    rows = table.findall("./tbody/tr")
                    self.assertEqual(len(rows), expected)
                    self.assertEqual(
                        [
                            row.find("./td/a")
                            .get("href")
                            .split("https://huggingface.co/", 1)[1]
                            for row in rows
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
                render_wiki_page(report),
                report["last_executed_at"],
                ranking_markdown=Path(hot_models.__file__)
                .with_name("Model-Ranking.md")
                .read_text(encoding="utf-8"),
            )
            self.assertNotIn("**Last execution:**", publish.call_args.args[0])
            self.assertIn(
                "<summary>Ranking and interpretation</summary>",
                publish.call_args.args[0],
            )
            self.assertEqual(report["generated_at"], original["generated_at"])

    def test_null_profile_tags_do_not_prevent_wiki_publication(self):
        original = saved_report(1)
        model_id = original["top_models"][0]["model_id"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch.object(hot_models, "collect", return_value=original),
                patch.object(
                    hot_models.HubClient,
                    "profile_metadata",
                    return_value=metadata(model_id, tags=None, cardData={"tags": None}),
                ),
                patch.object(hot_models.HubClient, "model_card", return_value=""),
                patch.object(hot_models.HubClient, "model_config", return_value={}),
                patch.object(
                    hot_models, "publish_wiki", return_value="wiki"
                ) as publish,
                patch.object(
                    httpx.Client,
                    "send",
                    side_effect=AssertionError("Unexpected HTTP request"),
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    hot_models.main(
                        [
                            "--output-dir",
                            str(output),
                            "--cache-dir",
                            str(output / ".cache"),
                        ]
                    ),
                    0,
                )
                publish.assert_called_once()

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

    def test_architecture_uses_full_configs_for_the_reported_models(self):
        for model_id, config, expected in (
            (
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                {
                    "architectures": ["DeepseekV41ForCausalLM"],
                    "text_config": {"n_routed_experts": 384, "num_experts_per_tok": 6},
                },
                "MoE",
            ),
            (
                "zai-org/GLM-5.3-Flash",
                {
                    "architectures": ["Glm5NextForConditionalGeneration"],
                    "text_config": {"n_routed_experts": 288, "num_experts_per_tok": 8},
                },
                "MoE",
            ),
            (
                "openbmb/MiniCPM5-2B",
                {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
                "Dense",
            ),
            (
                "black-forest-labs/flung-8b",
                {
                    "architectures": ["FlungModel"],
                    "model_type": "flung",
                    "d_model": 3584,
                    "depth": 34,
                    "mlp_type": "swiglu",
                    "mlp_ratio": 4,
                },
                "Dense",
            ),
        ):
            with self.subTest(model_id=model_id):
                data = metadata(
                    model_id, config={"architectures": config["architectures"]}
                )
                previous = copy.deepcopy(data)
                profile = describe_model(data, model_config=config)
                self.assertEqual(profile["architecture"], expected)
                self.assertEqual(data, previous)
                self.assertIn(
                    f"https://huggingface.co/{model_id}/blob/main/config.json",
                    profile["profile_sources"],
                )

    def test_dense_card_descriptions_allow_parameter_counts(self):
        for card in (
            "It is a dense 2B Transformer for local deployment.",
            "A dense 2.5B model.",
            "A dense single-stream transformer.",
        ):
            with self.subTest(card=card):
                self.assertEqual(
                    describe_model(metadata(), card)["architecture"], "Dense"
                )

    def test_dense_inference_requires_positive_evidence_and_respects_moe(self):
        for config, card, expected in (
            ({}, "", "unknown"),
            ({"architectures": ["CustomForCausalLM"]}, "", "unknown"),
            ({"architectures": ["FlungModel"]}, "", "unknown"),
            (
                {
                    "architectures": ["FlungModel"],
                    "model_type": "flung",
                    "num_local_experts": 8,
                },
                "",
                "MoE",
            ),
            (
                {
                    "architectures": ["FlungModel"],
                    "model_type": "flung",
                    "custom_expert_count": 8,
                },
                "",
                "unknown",
            ),
            (
                {"architectures": ["LlamaForCausalLM"], "num_local_experts": 8},
                "",
                "MoE",
            ),
            (
                {"architectures": ["LlamaForCausalLM"]},
                "A mixture-of-experts model.",
                "MoE",
            ),
            (
                {"architectures": ["LlamaForCausalLM"], "custom_expert_count": 8},
                "",
                "unknown",
            ),
            (
                {"text_config": {"architectures": ["CustomMoeForCausalLM"]}},
                "",
                "MoE",
            ),
            (
                {"architectures": ["LlamaForCausalLM"]},
                "A dense model and a mixture-of-experts model.",
                "unknown",
            ),
        ):
            with self.subTest(config=config, card=card):
                profile = describe_model(metadata(config=config), card)
                self.assertEqual(profile["architecture"], expected)
        profile = describe_model(
            metadata(pipeline_tag="feature-extraction"),
            model_config={"architectures": ["LlamaForCausalLM"]},
        )
        self.assertEqual(profile["architecture"], "Dense")

    def test_full_config_preserves_api_quantization_metadata(self):
        profile = describe_model(
            metadata(
                safetensors={"total": 763_205_315_794},
                config={"quantization_config": {"quant_method": "fp8"}},
            ),
            model_config={"text_config": {"n_routed_experts": 384}},
        )
        self.assertEqual(profile["architecture"], "MoE")
        self.assertIn("packing/scales", profile["additional_info"])

    def test_verified_dense_configs_override_family_card_moe_mentions(self):
        for model_type in (
            "qwen3",
            "qwen3_5",
            "qwen3_vl",
            "lfm3",
            "paddleocr_vl",
            "spark2_5",
        ):
            with self.subTest(model_type=model_type):
                config = {"model_type": model_type, "num_experts": None}
                profile = describe_model(
                    metadata(), "Our family includes mixture-of-experts models.", config
                )
                self.assertEqual(profile["architecture"], "Dense")
                config["num_experts"] = 128
                self.assertEqual(
                    describe_model(metadata(), model_config=config)["architecture"],
                    "MoE",
                )

    def test_nested_config_layouts_and_expert_aliases(self):
        for section in (
            "text_config",
            "vision_config",
            "audio_config",
            "llm_config",
            "language_config",
            "decoder_config",
            "decoder",
            "lm",
            "depth_config",
            "talker_config",
            "code_predictor_config",
            "architecture",
        ):
            for field in (
                "num_experts_per_token",
                "experts_per_token",
                "top_k_experts",
                "mova_num_experts",
                "mova_num_experts_per_tok",
            ):
                with self.subTest(section=section, field=field):
                    config = {section: {"text_config": {field: 8}}}
                    self.assertEqual(
                        describe_model(metadata(), model_config=config)["architecture"],
                        "MoE",
                    )
        config = {"model_type": "qwen3"}
        config["text_config"] = config
        self.assertEqual(
            describe_model(metadata(), model_config=config)["architecture"], "Dense"
        )

    def test_gemma4_moe_flag_does_not_hide_other_components(self):
        for enabled, expected in ((False, "Dense"), (True, "MoE")):
            with self.subTest(enabled=enabled):
                config = {
                    "text_config": {
                        "model_type": "gemma4_text",
                        "enable_moe_block": enabled,
                        "num_experts": 128,
                    }
                }
                self.assertEqual(
                    describe_model(metadata(), model_config=config)["architecture"],
                    expected,
                )
        config["text_config"]["enable_moe_block"] = False
        config["decoder_config"] = {"num_experts": 32}
        self.assertEqual(
            describe_model(metadata(), model_config=config)["architecture"], "MoE"
        )
        self.assertEqual(
            describe_model(metadata(), model_config={"model_type": "gemma4"})[
                "architecture"
            ],
            "unknown",
        )

    def test_empty_expert_fields_do_not_imply_moe(self):
        for value in (None, False, 0, [], {}):
            with self.subTest(value=value):
                self.assertEqual(
                    describe_model(
                        metadata(),
                        model_config={
                            "model_type": "llama",
                            "custom_expert_config": value,
                        },
                    )["architecture"],
                    "Dense",
                )
        for value in (True, -1, 1):
            with self.subTest(value=value):
                self.assertEqual(
                    describe_model(
                        metadata(),
                        model_config={
                            "num_experts_per_tok": value,
                        },
                    )["architecture"],
                    "unknown",
                )

    def test_dense_phrase_does_not_match_dense_captioning(self):
        self.assertEqual(
            describe_model(metadata(), "A Dense Causal Transformer.")["architecture"],
            "Dense",
        )
        self.assertEqual(
            describe_model(metadata(), "A model for dense region captioning.")[
                "architecture"
            ],
            "unknown",
        )

    def test_source_verified_fallbacks_are_exact_and_respect_expert_evidence(self):
        model_id = "luka0x12/Lyra-326M-base"
        profile = describe_model(metadata(model_id), model_config={"n_layer": 24})
        self.assertEqual(profile["architecture"], "Dense")
        self.assertIn(
            f"https://huggingface.co/{model_id}/blob/main/model.py",
            profile["profile_sources"],
        )
        self.assertIn("statically verified", " ".join(profile["profile_evidence"]))
        for config, expected in (
            ({"num_experts": 8}, "MoE"),
            ({"custom_expert_count": 8}, "unknown"),
        ):
            with self.subTest(config=config):
                profile = describe_model(metadata(model_id), model_config=config)
                self.assertEqual(profile["architecture"], expected)
                self.assertNotIn(
                    "statically verified", " ".join(profile["profile_evidence"])
                )
        self.assertEqual(
            describe_model(
                metadata("other/Lyra-326M-base"),
                model_config={
                    "n_layer": 24,
                },
            )["architecture"],
            "unknown",
        )

    def test_wan_dense_rule_is_variant_specific(self):
        card = "Our family uses MoE. It also has a dense model."
        for variant, expected in (("ti2v", "Dense"), ("t2v", "unknown")):
            with self.subTest(variant=variant):
                self.assertEqual(
                    describe_model(
                        metadata(),
                        card,
                        {
                            "_class_name": "WanModel",
                            "model_type": variant,
                        },
                    )["architecture"],
                    expected,
                )

    def test_missing_task_metadata_uses_generation_config_and_task_tags(self):
        for data, config, kind, architecture in (
            (
                metadata(pipeline_tag=None),
                {
                    "model_type": "qwen3_tts",
                    "architectures": ["Qwen3TTSForConditionalGeneration"],
                },
                "generative",
                "Dense",
            ),
            (
                metadata(pipeline_tag=None),
                {
                    "architectures": ["BailingMoeV3VLForConditionalGeneration"],
                    "llm_config": {"num_experts": 512},
                },
                "generative",
                "MoE",
            ),
            (
                metadata(pipeline_tag=None, tags=["conversational"]),
                {
                    "num_experts": 16,
                },
                "generative",
                "MoE",
            ),
            (
                metadata(pipeline_tag="image-text-to-image"),
                {
                    "llm_config": {"num_experts": 64},
                },
                "generative",
                "MoE",
            ),
            (
                metadata(pipeline_tag="voice-activity-detection"),
                {},
                "perception",
                "unknown",
            ),
            (metadata(pipeline_tag="mask-generation"), {}, "perception", "unknown"),
            (
                metadata(pipeline_tag=None, tags=["human-pose-estimation"]),
                {},
                "perception",
                "unknown",
            ),
            (metadata(pipeline_tag=None), {}, "unknown", "unknown"),
        ):
            with self.subTest(data=data, config=config):
                profile = describe_model(data, model_config=config)
                self.assertEqual(profile["model_type"], kind)
                self.assertEqual(profile["architecture"], architecture)
        profile = describe_model(
            metadata("yl4579/StyleTTS2-LJSpeech", pipeline_tag=None)
        )
        self.assertEqual(
            (profile["model_type"], profile["architecture"]), ("generative", "Dense")
        )

    def test_dense_moe_architecture_is_independent_of_task(self):
        for task, config, expected in (
            ("sentence-similarity", {"model_type": "xlm-roberta"}, "Dense"),
            ("fill-mask", {"model_type": "modernbert"}, "Dense"),
            ("feature-extraction", {"model_type": "bert"}, "Dense"),
            ("automatic-speech-recognition", {"model_type": "whisper"}, "Dense"),
            ("audio-classification", {"text_config": {"num_experts": 256}}, "MoE"),
            ("feature-extraction", {"model_type": "mistral_contrastive"}, "Dense"),
            ("feature-extraction", {"model_type": "embedding_gemma2"}, "Dense"),
            ("automatic-speech-recognition", {"model_type": "cohere_asr_v2"}, "Dense"),
            ("automatic-speech-recognition", {"model_type": "gigaam"}, "Dense"),
            ("image-segmentation", {"model_type": "ben3"}, "Dense"),
            ("time-series-forecasting", {"model_type": "chronos3"}, "Dense"),
        ):
            with self.subTest(task=task):
                self.assertEqual(
                    describe_model(metadata(pipeline_tag=task), model_config=config)[
                        "architecture"
                    ],
                    expected,
                )

    def test_enrichment_replaces_stale_profile_warnings(self):
        report = saved_report(1)
        model_id = report["top_models"][0]["model_id"]
        report["warnings"] = [
            f"Model profile config for {model_id} unavailable: HTTP 404",
            "Original collection was capped",
        ]
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 1)
            try:
                with (
                    patch.object(
                        client, "profile_metadata", return_value=metadata(model_id)
                    ),
                    patch.object(client, "model_card", return_value=""),
                    patch.object(
                        client, "model_config", return_value={"model_type": "llama"}
                    ),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    hot_models.enrich_report(report, client, 1)
            finally:
                client.close()
        self.assertEqual(report["warnings"], ["Original collection was capped"])

    def test_enrichment_fetches_full_config_without_changing_ranking(self):
        report = saved_report(1)
        previous = copy.deepcopy(report["all_ranked_models"][0])
        model_id = previous["model_id"]
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 3)
            try:
                with (
                    patch.object(
                        client, "profile_metadata", return_value=metadata(model_id)
                    ),
                    patch.object(
                        client, "model_card", return_value="A general assistant."
                    ),
                    patch.object(
                        client,
                        "model_config",
                        return_value={"text_config": {"n_routed_experts": 384}},
                    ) as config_request,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    hot_models.enrich_report(report, client, 3)
                config_request.assert_called_once_with(model_id)
            finally:
                client.close()
        row = report["all_ranked_models"][0]
        self.assertEqual(row["architecture"], "MoE")
        self.assertIs(report["top_models"][0], row)
        for field in ("score", "score_breakdown", "base_likes", "base_downloads_30d"):
            self.assertEqual(row[field], previous[field])

    def test_missing_full_config_warns_and_uses_available_evidence(self):
        report = saved_report(1)
        model_id = report["all_ranked_models"][0]["model_id"]
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 3)
            try:
                with (
                    patch.object(
                        client,
                        "profile_metadata",
                        return_value=metadata(
                            model_id, config={"architectures": ["LlamaForCausalLM"]}
                        ),
                    ),
                    patch.object(client, "model_card", return_value=""),
                    patch.object(
                        client, "model_config", side_effect=ValueError("Unavailable")
                    ),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    hot_models.enrich_report(report, client, 3)
            finally:
                client.close()
        self.assertEqual(report["top_models"][0]["architecture"], "Dense")
        self.assertIn(
            f"Model profile config for {model_id} unavailable: ValueError",
            report["warnings"],
        )
        self.assertFalse(
            any(
                "config.json" in source
                for source in report["top_models"][0]["profile_sources"]
            )
        )

    def test_model_config_is_cached_and_requires_a_json_object(self):
        model_id = "publisher/model"
        url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
        config = {"text_config": {"n_routed_experts": 384}}
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 1)
            try:
                response = httpx.Response(
                    200, json=config, request=httpx.Request("GET", url)
                )
                with patch.object(client.http, "get", return_value=response) as request:
                    self.assertEqual(client.model_config(model_id), config)
                    self.assertEqual(client.model_config(model_id), config)
                request.assert_called_once()
                with patch.object(client, "get", return_value=([], None)):
                    with self.assertRaisesRegex(ValueError, "JSON object"):
                        client.model_config(model_id)
                with patch.object(client, "get") as request:
                    with self.assertRaises(ValueError):
                        client.model_config("invalid/model/extra")
                    request.assert_not_called()
            finally:
                client.close()

    def test_only_model_cards_and_configs_are_allowed_resolved_files(self):
        for url in (
            "https://huggingface.co/publisher/model/resolve/main/config.json",
            "https://huggingface.co/publisher/model/resolve/abcdef/config.json",
            "https://huggingface.co/publisher/model/resolve/main/README.md",
            "https://huggingface.co/publisher/model/resolve/main/model_index.json",
            "https://huggingface.co/publisher/model/resolve/main/transformer/config.json",
            "https://huggingface.co/publisher/model/resolve/main/unet/config.json",
        ):
            with self.subTest(url=url):
                hot_models.HubClient.validate_url(url)
        for url in (
            "https://huggingface.co/publisher/model/resolve/main/model.safetensors",
            "https://huggingface.co/publisher/model/resolve/main/modeling.py",
            "https://huggingface.co/publisher/model/resolve/main/transformer/modeling.py",
            "https://huggingface.co/publisher/model/resolve/main/unknown/config.json",
            "https://example.com/publisher/model/resolve/main/config.json",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                hot_models.HubClient.validate_url(url)

    def test_diffusion_config_fallback_after_missing_root_config(self):
        model_id = "publisher/model"
        root = f"https://huggingface.co/{model_id}/resolve/main"
        missing = httpx.HTTPStatusError(
            "Missing",
            request=httpx.Request("GET", f"{root}/config.json"),
            response=httpx.Response(404),
        )
        for component in ("transformer", "unet"):
            with (
                self.subTest(component=component),
                tempfile.TemporaryDirectory() as directory,
            ):
                client = hot_models.HubClient(Path(directory), False, 3600, 1)
                index = {
                    "_class_name": "FluxPipeline",
                    component: ["diffusers", "Model"],
                }
                component_config = {"_class_name": "FluxTransformer2DModel"}
                try:
                    with patch.object(
                        client,
                        "get",
                        side_effect=[
                            missing,
                            (index, None),
                            (component_config, None),
                        ],
                    ) as request:
                        config = client.model_config(model_id)
                    self.assertEqual(
                        [call.args[0] for call in request.call_args_list],
                        [
                            f"{root}/config.json",
                            f"{root}/model_index.json",
                            f"{root}/{component}/config.json",
                        ],
                    )
                    self.assertEqual(
                        config,
                        {"model_index": index, f"{component}_config": component_config},
                    )
                    profile = describe_model(
                        metadata(model_id, pipeline_tag="text-to-image"),
                        model_config=config,
                    )
                    self.assertEqual(profile["architecture"], "Dense")
                    self.assertIn(
                        f"https://huggingface.co/{model_id}/blob/main/model_index.json",
                        profile["profile_sources"],
                    )
                    self.assertIn(
                        f"https://huggingface.co/{model_id}/blob/main/{component}/config.json",
                        profile["profile_sources"],
                    )
                    self.assertNotIn(
                        f"https://huggingface.co/{model_id}/blob/main/config.json",
                        profile["profile_sources"],
                    )
                    self.assertIn(
                        "Diffusion model index/component",
                        " ".join(profile["profile_evidence"]),
                    )
                finally:
                    client.close()

    def test_diffusion_config_fallback_keeps_index_when_component_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            client = hot_models.HubClient(Path(directory), False, 3600, 1)
            missing = httpx.HTTPStatusError(
                "Missing",
                request=httpx.Request("GET", "https://huggingface.co"),
                response=httpx.Response(404),
            )
            index = {
                "_class_name": "FluxPipeline",
                "transformer": ["diffusers", "Model"],
            }
            try:
                with patch.object(
                    client, "get", side_effect=[missing, (index, None), missing]
                ):
                    self.assertEqual(
                        client.model_config("publisher/model"), {"model_index": index}
                    )
            finally:
                client.close()

    def test_diffusion_config_does_not_bypass_gates_or_other_errors(self):
        for status in (401, 403, 429, 500):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as directory,
            ):
                client = hot_models.HubClient(Path(directory), False, 3600, 1)
                error = httpx.HTTPStatusError(
                    "Unavailable",
                    request=httpx.Request("GET", "https://huggingface.co"),
                    response=httpx.Response(status),
                )
                try:
                    with patch.object(client, "get", side_effect=error) as request:
                        with self.assertRaises(httpx.HTTPStatusError):
                            client.model_config("publisher/model")
                        request.assert_called_once()
                finally:
                    client.close()

    def test_diffusion_fallback_rejects_non_object_json(self):
        missing = httpx.HTTPStatusError(
            "Missing",
            request=httpx.Request("GET", "https://huggingface.co"),
            response=httpx.Response(404),
        )
        for replies in (
            [missing, ([], None)],
            [missing, ({"transformer": ["diffusers", "Model"]}, None), ([], None)],
        ):
            with (
                self.subTest(replies=replies),
                tempfile.TemporaryDirectory() as directory,
            ):
                client = hot_models.HubClient(Path(directory), False, 3600, 1)
                try:
                    with patch.object(client, "get", side_effect=replies):
                        with self.assertRaisesRegex(ValueError, "JSON object"):
                            client.model_config("publisher/model")
                finally:
                    client.close()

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
        self.assertEqual(profile["architecture"], "Dense")

    def test_ambiguous_family_parameter_counts_use_checkpoint_tensors(self):
        cards = (
            "The Llama 3 family includes 8B and 70B parameters.",
            "The Llama 3 family includes 8B and\n70B parameters.",
            "The Llama 3 family includes\n8B and\n70B parameters.",
            "- The Llama 3 family includes 8B and\n  70B parameters.",
            "The family includes an 8B model and a 70B-parameter model.",
            "An 8B-parameter model. A 70B-parameter model.",
            "Parameters: 8B and 70B",
            "Parameters: 8B\nParameters: 70B",
            "| Property | Value |\n| --- | --- |\n| Parameters | 8B and 70B |",
        )
        for model_id in (
            "meta-llama/Meta-Llama-3-8B",
            "meta-llama/Meta-Llama-3-8B-Instruct",
        ):
            for card in cards:
                with self.subTest(model_id=model_id, card=card):
                    profile = describe_model(
                        metadata(model_id, safetensors={"total": 8_030_000_000}), card
                    )
                    self.assertEqual(profile["parameters_b"], 8.03)
                    self.assertEqual(
                        profile["parameter_count_source"],
                        "Hub safetensors element count (approximation)",
                    )
                    profile = describe_model(metadata(model_id), card)
                    self.assertIsNone(profile["parameters_b"])
                    self.assertEqual(profile["parameter_count_source"], "unknown")

    def test_checkpoint_specification_overrides_ambiguous_family_prose(self):
        card = (
            "The family includes 8B and 70B parameters.\n\n"
            "| Property | 8B | 70B |\n"
            "| --- | --- | --- |\n"
            "| Total parameters | 8B | 70B |\n"
        )
        for model_id, expected in (
            ("meta-llama/Meta-Llama-3-8B", 8),
            ("meta-llama/Meta-Llama-3-70B", 70),
        ):
            with self.subTest(model_id=model_id):
                profile = describe_model(metadata(model_id), card)
                self.assertEqual(profile["parameters_b"], expected)
                self.assertEqual(
                    profile["parameter_count_source"], "publisher model card"
                )

    def test_total_parameter_counts_exclude_active_and_effective_sizes(self):
        for card in (
            "A model with 70B parameters and 3B active parameters.",
            "A model with 70B parameters and 3B effective parameters.",
            "A model with 70B parameters and 3B parameters per token.",
            "Parameters: 70B total, 3B active",
            "A model with 70B parameters. It has 70 billion parameters.",
            "A model with 70 BILLION parameters.",
            "| Property | Value |\n| --- | --- |\n| Parameters | 70B total, 3B active |",
        ):
            with self.subTest(card=card):
                profile = describe_model(metadata(), card)
                self.assertEqual(profile["parameters_b"], 70)
                self.assertEqual(
                    profile["parameter_count_source"], "publisher model card"
                )

    def test_parameter_size_followup_examples(self):
        for card, expected in (
            ("The Llama 3 family includes 8B and\n70B parameters.", None),
            ("The Llama 3 family includes 8B and 70B parameters.", None),
            (
                "Parameters: 7B\n\nWe compare against a 13B parameters baseline.",
                7,
            ),
            ("The model has 8B parameters and was trained on 15T tokens.", 8),
            ("Our 3B parameters model beats Llama 70B.", 3),
        ):
            with self.subTest(card=card):
                self.assertEqual(
                    reported_sizes(card, {}, "Dense"), (expected, None, None)
                )

    def test_parameter_paragraphs_preserve_markdown_boundaries(self):
        body = (
            "The family includes 8B and\n70B parameters.\n\n"
            "## Models\n"
            "- A list item includes 8B and\n  70B parameters.\n"
            "- Another item.\n\n"
            "1. A numbered item\n   with a continuation.\n\n"
            "> A quoted\n> paragraph."
        )
        self.assertEqual(
            parameter_paragraphs(body),
            [
                "The family includes 8B and 70B parameters.",
                "## Models",
                "- A list item includes 8B and 70B parameters.",
                "- Another item.",
                "1. A numbered item with a continuation.",
                "A quoted paragraph.",
            ],
        )

    def test_parameter_labels_override_comparison_prose(self):
        for label in (
            "Parameters: 7B",
            "Total parameters: 7B",
            "Number of parameters: 7B",
            "- Parameters: 7B",
            "## Parameters\n7B",
            "Parameters:\n7B",
        ):
            for separator in ("\n", "\n\n"):
                card = (
                    label + separator + "We compare against a 13B parameters baseline."
                )
                with self.subTest(card=card):
                    profile = describe_model(
                        metadata(
                            safetensors={"total": 1_750_000_000},
                            config={"quantization_config": {"quant_method": "gptq"}},
                        ),
                        card,
                    )
                    self.assertEqual(profile["parameters_b"], 7)
                    self.assertEqual(
                        profile["parameter_count_source"], "publisher model card"
                    )

    def test_ambiguous_explicit_parameter_counts_do_not_use_prose(self):
        for label in (
            "Parameters: 8B and 70B",
            "Parameters: 8B and\n70B",
            "Parameters: 8B\nParameters: 70B",
        ):
            with self.subTest(label=label):
                card = label + "\n\nA model with 7B parameters."
                self.assertIsNone(reported_sizes(card, {}, "Dense")[0])
        self.assertIsNone(
            reported_sizes(
                "A model with 7B parameters.", {"parameters": "8B and 70B"}, "Dense"
            )[0]
        )
        self.assertEqual(
            reported_sizes(
                "Parameters: 3B\n\nWe compare against a 13B parameters baseline.",
                {"total parameters": "7B"},
                "Dense",
            )[0],
            7,
        )

    def test_prose_parameter_counts_ignore_unrelated_sizes(self):
        for card, expected in (
            ("The model has 8B parameters and was trained on 15 trillion tokens.", 8),
            ("The model was trained on 15T tokens and has 8B parameters.", 8),
            ("The model has 8B parameters\nand was trained on 15T tokens.", 8),
            ("Our 3B parameters model beats Llama 70B.", 3),
            ("Compared with Llama 70B, our model has 3B parameters.", 3),
            ("The model has 8B parameters with an 8M-token context window.", 8),
        ):
            with self.subTest(card=card):
                profile = describe_model(metadata(), card)
                self.assertEqual(profile["parameters_b"], expected)
                self.assertEqual(
                    profile["parameter_count_source"], "publisher model card"
                )

    def test_coordinated_parameter_lists_are_ambiguous(self):
        for card in (
            "The family includes 8B, 70B, and 405B parameters.",
            "The family includes 8B,\n70B, and\n405B parameters.",
            "The family includes 8B or 70B parameters.",
            "The family includes 8B/70B parameters.",
        ):
            with self.subTest(card=card):
                self.assertIsNone(reported_sizes(card, {}, "Dense")[0])
        self.assertEqual(
            reported_sizes("Both have 7B and 7B parameters.", {}, "Dense")[0], 7
        )

    def test_active_parameter_lists_do_not_become_total_counts(self):
        for card in (
            "The model uses 3B and 7B parameters per token, with 70B parameters total.",
            "The model activates 3B and 7B parameters, with 70B parameters total.",
            "Parameters: 3B active, 70B total",
        ):
            with self.subTest(card=card):
                self.assertEqual(reported_sizes(card, {}, "Dense")[0], 70)

    def test_shared_unit_family_sizes_use_checkpoint_fallback(
        self: "HotModelsTests",
    ) -> None:
        cards: tuple[str, ...] = (
            "The family consists of 8 and 70B parameters.",
            "The family contains 7, 13 and 70 billion parameters.",
            "The family ranges from 0.5 to 72 billion parameters.",
            "The family ranges from 0.5 to\n72 billion parameters.",
            "The family includes 8/70B parameters.",
            "The family includes 8–70B parameters.",
            "Parameters: 8 and 70B",
            "Parameters: 0.5 to 72 billion",
            "Parameters: 8B parameters and 70B parameters",
            "| Property | Value |\n| --- | --- |\n| Parameters | 8 and 70B |",
            "| Property | Value |\n| --- | --- |\n| Parameters | 0.5 to 72 billion |",
        )
        for card in cards:
            for total in (8_030_000_000, None):
                with self.subTest(card=card, total=total):
                    profile: dict[str, object] = describe_model(
                        metadata("org/model-8B", safetensors={"total": total}), card
                    )
                    self.assertEqual(
                        profile["parameters_b"], 8.03 if total is not None else None
                    )
                    self.assertEqual(
                        profile["parameter_count_source"],
                        (
                            "Hub safetensors element count (approximation)"
                            if total is not None
                            else "unknown"
                        ),
                    )

    def test_shared_units_preserve_checkpoint_and_active_count_rules(
        self: "HotModelsTests",
    ) -> None:
        family = "The family ranges from 0.5 to 72 billion parameters."
        self.assertEqual(
            reported_sizes("Parameters: 8B\n\n" + family, {}, "Dense")[0], 8
        )
        self.assertEqual(
            reported_sizes(family, {"total parameters": "8B"}, "Dense")[0], 8
        )
        self.assertIsNone(
            reported_sizes(
                "Parameters: 8 and 70B\n\nA model with 7B parameters.", {}, "Dense"
            )[0]
        )
        self.assertEqual(
            reported_sizes("Both have 1000, 1000M and 1, 1B parameters.", {}, "Dense")[
                0
            ],
            1,
        )
        self.assertEqual(
            reported_sizes("We compare GPT-2 and a 3B-parameter model.", {}, "Dense")[
                0
            ],
            3,
        )
        self.assertEqual(
            reported_sizes(
                "The model uses 3 and 7B parameters per token, with 70B parameters total.",
                {},
                "MoE",
            )[0],
            70,
        )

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
