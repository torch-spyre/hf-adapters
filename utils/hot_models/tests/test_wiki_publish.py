import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import wiki_publish
from test_hot_models import saved_report


class WikiPublishTests(unittest.TestCase):
    def test_wiki_starts_with_the_table_without_introductory_metadata(self):
        report = saved_report(1)
        report["last_executed_at"] = "2026-12-08T06:12:34+00:00"
        markdown = wiki_publish.render_wiki_page(report)
        self.assertTrue(markdown.startswith("<table>\n"))
        self.assertFalse(any(line.startswith("#") for line in markdown.splitlines()))
        for removed_text in (
            "Last execution:",
            "Hugging Face data collected:",
            "2026-12-08 06:12:34 UTC",
            "2026-12-07 00:00:00 UTC",
            "ranked base checkpoints",
            "Recent ecosystem window:",
            "This is a popularity and ecosystem-adoption radar",
            "A model appearing here is not a claim that hf-adapters supports it",
            "The data timestamp above",
        ):
            with self.subTest(removed_text=removed_text):
                self.assertNotIn(removed_text, markdown)

    def test_html_table_includes_ranking_and_explicit_base_counters(self):
        markdown = wiki_publish.render_wiki_page(saved_report(1))
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        self.assertEqual(
            [header.text for header in table.findall("./thead/tr/th")],
            [
                "Model",
                "Type",
                "Size",
                "Arch",
                "Info",
                "Score",
            ],
        )
        self.assertEqual(len(wiki_publish.WIKI_COLUMNS), 6)
        self.assertTrue(
            all(len(row.findall("td")) == 6 for row in table.findall("./tbody/tr"))
        )

    def test_expandable_columns_have_wider_headers(self):
        markdown = wiki_publish.render_wiki_page(saved_report(1))
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        headers = table.findall("./thead/tr/th")
        self.assertEqual(headers[4].attrib, {"width": "110"})
        self.assertEqual(headers[5].attrib, {"width": "100"})
        self.assertTrue(all(not header.attrib for header in headers[:4]))

    def test_sizes_use_billions_or_trillions_with_half_up_rounding(self):
        for value, expected in (
            (35, "35B"),
            (26, "26B"),
            (7.5, "8B"),
            (763.2053, "763B"),
            (999.9, "1000B"),
            (1000, "1000B"),
            (1000.1, "1T"),
            (2000, "2T"),
            (2750, "2.8T"),
            (2800, "2.8T"),
            (2999, "3T"),
            (0, "0B"),
            (None, "—"),
        ):
            with self.subTest(value=value):
                row = {"parameters_b": value}
                self.assertEqual(wiki_publish.model_cell(row, "parameters_b"), expected)
                self.assertEqual(row["parameters_b"], value)
        self.assertEqual(wiki_publish.model_cell({}, "parameters_b"), "—")

    def test_sub_billion_sizes_use_millions_without_rounding_to_zero(self):
        for value, expected in (
            (0.0227, "23M"),
            (0.11, "110M"),
            (0.49, "490M"),
            (0.5, "500M"),
            (0.999, "999M"),
            (0.0015, "2M"),
            (0.0004, "0.4M"),
            (0.000000001, "1e-06M"),
            (1, "1B"),
        ):
            with self.subTest(value=value):
                row = {"parameters_b": value}
                self.assertEqual(wiki_publish.model_cell(row, "parameters_b"), expected)
                self.assertEqual(row["parameters_b"], value)

    def test_interpretation_and_model_notes_are_collapsed_by_default(self):
        markdown = wiki_publish.render_wiki_page(saved_report(1))
        summary = "<details>\n<summary>Ranking and interpretation</summary>\n\n"
        self.assertIn(summary, markdown)
        before_panel, panel_and_rest = markdown.split(summary, 1)
        panel, after_panel = panel_and_rest.split("</details>", 1)
        self.assertNotIn("Model names link to Hugging Face.", before_panel)
        self.assertTrue(panel.startswith("- Model names link to Hugging Face."))
        self.assertIn("Use horizontal scrolling to view all columns.", panel)
        self.assertIn("- Default priority:", panel)
        self.assertIn(
            "general-purpose and coding/agentic generative models together", panel
        )
        self.assertIn(
            "Image, Audio, Video and Medical classes at equal priority", panel
        )
        self.assertIn("Popularity sorts within each priority tier", panel)
        self.assertIn("- Popularity score uses momentum", panel)
        self.assertIn("<details>\n<summary>Refresh</summary>", after_panel)
        self.assertNotIn("<details open", markdown)

    def test_refresh_is_a_separate_collapsed_panel(self):
        markdown = wiki_publish.render_wiki_page(saved_report(1))
        summary = "<details>\n<summary>Refresh</summary>\n\n"
        self.assertIn(summary, markdown)
        panel = markdown.split(summary, 1)[1].split("</details>", 1)[0]
        self.assertIn("The Model Radar workflow is scheduled", panel)
        self.assertIn("[Script and usage]", panel)
        self.assertIn("[Workflow]", panel)
        self.assertNotIn("<details open", markdown)

    def test_ranking_guide_link_is_visible_without_expanding_a_panel(self):
        markdown = wiki_publish.render_wiki_page(saved_report(1))
        after_table = markdown.split("</table>", 1)[1]
        before_panel = after_table.split("<details>", 1)[0]
        self.assertIn(
            "[Model Ranking: formula and worked Qwen examples]"
            "(https://github.com/torch-spyre/hf-adapters/wiki/Model-Ranking)",
            before_panel,
        )

    def test_coverage_warnings_remain_a_separate_collapsed_panel(self):
        report = saved_report(1)
        report["warnings"] = ["Incomplete lineage"]
        markdown = wiki_publish.render_wiki_page(report)
        self.assertEqual(markdown.count("<details>"), 5)
        self.assertEqual(markdown.count("</details>"), 5)
        self.assertIn(
            "<details>\n<summary>Coverage warnings (1)</summary>\n\n- Incomplete lineage",
            markdown,
        )
        self.assertNotIn("<details open", markdown)

    def test_untrusted_cells_are_escaped_without_markdown_backslashes(self):
        report = saved_report(1)
        row = report["top_models"][0]
        row["purpose"] = "<script>bad</script> | line\nnext [link](https://example.com)"
        row["additional_info"] = "text | with | pipes"
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        rows = table.findall("./tbody/tr")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0].findall("td")), 6)
        self.assertNotIn("<script>", markdown)
        self.assertIn("&lt;script&gt;", markdown)
        self.assertIn(
            "| line next [link]",
            "".join(rows[0].findall("td")[4].find("./details/p[1]").itertext()),
        )
        self.assertEqual(
            rows[0].findall("td")[4].find("./details/p[2]").text, "text | with | pipes"
        )

    def test_additional_info_has_an_escaped_purpose_prefix(self):
        report = saved_report(1)
        report["top_models"][0]["purpose"] = '<img src="bad" onerror="bad">'
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        panel = table.find("./tbody/tr/td[5]/details")
        self.assertIsNotNone(panel)
        self.assertEqual(panel.find("summary").text, "Details")
        self.assertNotIn("open", panel.attrib)
        self.assertEqual(
            "".join(panel.find("p").itertext()),
            'Purpose: <img src="bad" onerror="bad">',
        )
        self.assertEqual(
            panel.find("./p[2]").text, report["top_models"][0]["additional_info"]
        )
        self.assertEqual(list(panel.iter("img")), [])

    def test_additional_info_handles_missing_purpose_or_notes(self):
        for row, expected in (
            ({"purpose": "Assistant"}, ["Purpose: Assistant"]),
            ({"additional_info": "Notes"}, ["Notes"]),
            ({"purpose": None, "additional_info": "Notes"}, ["Notes"]),
            ({"purpose": "Assistant", "additional_info": ""}, ["Purpose: Assistant"]),
        ):
            with self.subTest(row=row):
                panel = ElementTree.fromstring(
                    wiki_publish.model_cell(row, "additional_info")
                )
                self.assertNotIn("open", panel.attrib)
                self.assertEqual(
                    ["".join(paragraph.itertext()) for paragraph in panel.findall("p")],
                    expected + ["Raw stats:"],
                )
        for row in ({}, {"purpose": None}, {"purpose": "", "additional_info": ""}):
            with self.subTest(row=row):
                self.assertEqual(wiki_publish.model_cell(row, "additional_info"), "—")

    def test_additional_info_is_an_escaped_collapsed_panel(self):
        report = saved_report(1)
        report["top_models"][0]["additional_info"] = '<img src="bad" onerror="bad">'
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        panel = table.find("./tbody/tr/td[5]/details")
        self.assertIsNotNone(panel)
        self.assertEqual(panel.find("summary").text, "Details")
        self.assertNotIn("open", panel.attrib)
        self.assertEqual(panel.find("./p[2]").text, '<img src="bad" onerror="bad">')
        self.assertEqual(list(panel.iter("img")), [])

    def test_additional_info_ends_with_both_raw_base_counters(self):
        report = saved_report(1)
        report["top_models"][0].update(base_likes=6396, base_downloads_30d=133411)
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        panel = table.find("./tbody/tr/td[5]/details")
        self.assertIsNotNone(panel)
        self.assertEqual(panel.find("summary").text, "Details")
        self.assertNotIn("open", panel.attrib)
        self.assertEqual(
            [child.tag for child in panel], ["summary", "p", "p", "p", "ul"]
        )
        self.assertEqual(panel.find("./p[3]/strong").text, "Raw stats:")
        self.assertEqual(len(list(panel.iter("details"))), 1)
        self.assertEqual(
            ["".join(item.itertext()) for item in panel.findall("./ul/li")],
            ["Likes: 6,396", "Downloads (30d): 133,411"],
        )

    def test_additional_info_preserves_zero_and_unknown_base_counters(self):
        for row, expected in (
            (
                {"base_likes": 0, "base_downloads_30d": None},
                ["Likes: 0", "Downloads (30d): —"],
            ),
            (
                {"base_likes": None, "base_downloads_30d": 0},
                ["Likes: —", "Downloads (30d): 0"],
            ),
            ({"purpose": "Assistant"}, ["Likes: —", "Downloads (30d): —"]),
        ):
            with self.subTest(row=row):
                panel = ElementTree.fromstring(
                    wiki_publish.model_cell(row, "additional_info")
                )
                self.assertNotIn("open", panel.attrib)
                self.assertEqual(
                    panel.findall("p")[-1].find("strong").text, "Raw stats:"
                )
                self.assertEqual(
                    ["".join(item.itertext()) for item in panel.findall("./ul/li")],
                    expected,
                )

    def test_ranking_panel_displays_inputs_contributions_and_normalization(self):
        report = saved_report(1)
        row = report["top_models"][0]
        row.update(
            score=97.2042,
            weighted_downloads_30d=14122442.775,
            download_rate_proxy=3687934.4835579856,
            age_days=4.79,
            preference_group="general-purpose",
            derivative_scan_incomplete=True,
        )
        row["raw_signals"]["downloads"] = row["download_rate_proxy"]
        row["normalized_signals"]["downloads"] = 1.0
        row["score_breakdown"]["downloads"] = 20.0
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        panel = table.find("./tbody/tr/td[6]/details")
        self.assertEqual("".join(panel.find("summary").itertext()), "97.2")
        self.assertNotIn("/ 100", markdown)
        self.assertNotIn("open", panel.attrib)
        text = "".join(panel.itertext())
        self.assertIn("raw repository counters", text)
        self.assertIn("20.0 maximum points × 1.000000 = 20.0000 points", text)
        self.assertIn("14,122,442.775", text)
        self.assertIn("3,687,934.484", text)
        self.assertIn("ln(1 + input) / ln(1 + cohort maximum)", text)
        self.assertIn("Each derivative uses its own age", text)
        self.assertIn("observed lower bounds", text)
        self.assertIn("Group: general-purpose", text)
        self.assertIn(
            "Priority tier first, then descending score within each tier", text
        )

    def test_ranking_panel_respects_popularity_only_policy(self):
        report = saved_report(1)
        report["parameters"]["ranking_mode"] = "popularity"
        markdown = wiki_publish.render_wiki_page(report)
        self.assertIn("without purpose-group preferences", markdown)
        self.assertNotIn("Priority tier first", markdown)

    def test_score_order_does_not_relabel_or_normalize_raw_base_counters(self):
        report = saved_report(2)
        first, second = report["top_models"]
        first.update(score=97.2042, base_likes=6396, base_downloads_30d=133411)
        second.update(score=67.5048, base_likes=21134, base_downloads_30d=4291920)
        markdown = wiki_publish.render_wiki_page(report)
        table = ElementTree.fromstring(markdown.split("</table>", 1)[0] + "</table>")
        rows = table.findall("./tbody/tr")
        self.assertEqual(
            [row.find("./td[6]/details/summary/strong").text for row in rows],
            ["97.2", "67.5"],
        )
        self.assertEqual(
            [row.find("./td[5]/details/ul/li[1]").find("strong").tail for row in rows],
            [" 6,396", " 21,134"],
        )
        self.assertEqual(
            [row.find("./td[5]/details/ul/li[2]").find("strong").tail for row in rows],
            [" 133,411", " 4,291,920"],
        )

    def test_model_links_escape_names_and_encode_attribute_characters(self):
        row = {"model_id": 'publisher/model" onclick="bad'}
        link = ElementTree.fromstring(wiki_publish.model_cell(row, "model_id"))
        self.assertEqual(link.text, row["model_id"])
        self.assertEqual(set(link.attrib), {"href"})
        self.assertIn("%22%20onclick%3D%22bad", link.get("href"))

    def test_type_labels_are_capitalized_without_changing_stored_values(self):
        for value, expected in (
            ("generative", "Generative"),
            ("embedding", "Embedding"),
            ("perception", "Perception"),
            ("unknown", "Unknown"),
            ("masked-language", "Masked-language"),
            ("decision/policy", "Decision/policy"),
            (None, "—"),
            ("", "—"),
        ):
            with self.subTest(value=value):
                row = {"model_type": value}
                self.assertEqual(wiki_publish.model_cell(row, "model_type"), expected)
                self.assertEqual(row["model_type"], value)

    def test_architecture_vectors_and_unknown_multimodality(self):
        for architecture in ("Dense", "dense"):
            with self.subTest(architecture=architecture):
                self.assertEqual(
                    wiki_publish.model_cell(
                        {"model_type": "generative", "architecture": architecture},
                        "architecture_or_vectors",
                    ),
                    "Dense",
                )
        self.assertEqual(
            wiki_publish.model_cell(
                {"model_type": "embedding", "embedding_vector_type": "multi-vector"},
                "architecture_or_vectors",
            ),
            "Multi-vector",
        )
        for architecture in ("Dense", "dense", "MoE"):
            with self.subTest(embedding_architecture=architecture):
                self.assertEqual(
                    wiki_publish.model_cell(
                        {
                            "model_type": "embedding",
                            "architecture": architecture,
                            "embedding_vector_type": "multi-vector",
                        },
                        "architecture_or_vectors",
                    ),
                    f"{'Dense' if architecture == 'dense' else architecture} / Multi-vector",
                )
        self.assertEqual(
            wiki_publish.model_cell(
                {"model_type": "generative", "architecture": "MoE"},
                "architecture_or_vectors",
            ),
            "MoE",
        )
        self.assertEqual(
            wiki_publish.model_cell(
                {"architecture": "unknown"}, "architecture_or_vectors"
            ),
            "Unknown",
        )
        self.assertEqual(
            wiki_publish.model_cell({"is_multimodal": None}, "is_multimodal"), "Unknown"
        )
        self.assertEqual(
            wiki_publish.model_cell(
                {"derived_models_observed": 300, "derivative_scan_incomplete": True},
                "derived_models_observed",
            ),
            "300+",
        )

    def test_git_credentials_do_not_appear_in_command_arguments(self):
        with (
            patch.object(wiki_publish.shutil, "which", return_value="/usr/bin/gh"),
            patch.object(
                wiki_publish.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ) as run,
        ):
            wiki_publish.git_command(["push", "origin", "HEAD"])
        self.assertIn(
            "credential.helper=!gh auth git-credential", run.call_args.args[0]
        )
        self.assertNotIn("--force", run.call_args.args[0])
        self.assertTrue(run.call_args.kwargs["capture_output"])

    def test_git_errors_and_timeouts_are_reported(self):
        with patch.object(
            wiki_publish.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, "", "Rejected"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Rejected"):
                wiki_publish.git_command(["push", "origin", "HEAD"])
        with patch.object(
            wiki_publish.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("git", 120),
        ):
            with self.assertRaisesRegex(RuntimeError, "TimeoutExpired"):
                wiki_publish.git_command(["push", "origin", "HEAD"])

    def test_only_the_radar_page_is_staged_committed_and_pushed(self):
        operations = []

        def git(arguments, directory=None, *, allow_failure=False):
            operations.append(arguments)
            if arguments[0] == "clone":
                checkout = Path(arguments[-1])
                checkout.mkdir()
                (checkout / "Home.md").write_text("Existing home page")
            elif arguments[0] == "diff":
                self.assertEqual(
                    (directory / "Model-Radar.md").read_text(), "New radar page"
                )
                self.assertEqual(
                    (directory / "Home.md").read_text(), "Existing home page"
                )
                return subprocess.CompletedProcess(arguments, 1, "", "")
            return subprocess.CompletedProcess(arguments, 0, "", "")

        with patch.object(wiki_publish, "git_command", side_effect=git):
            page = wiki_publish.publish_wiki(
                "New radar page", "2026-12-07T06:00:00+00:00"
            )
        self.assertTrue(page.endswith("/wiki/Model-Radar"))
        self.assertIn(["add", "--", "Model-Radar.md"], operations)
        self.assertEqual(operations[-1], ["push", "origin", "HEAD"])
        self.assertTrue(any("commit" in operation for operation in operations))

    def test_unchanged_page_is_not_committed_or_pushed(self):
        operations = []

        def git(arguments, directory=None, *, allow_failure=False):
            operations.append(arguments)
            if arguments[0] == "clone":
                Path(arguments[-1]).mkdir()
            return subprocess.CompletedProcess(arguments, 0, "", "")

        with patch.object(wiki_publish, "git_command", side_effect=git):
            wiki_publish.publish_wiki("Same page", "2026-12-07T06:00:00+00:00")
        self.assertFalse(
            any(
                "commit" in operation or "push" in operation for operation in operations
            )
        )

    def test_wiki_push_rebases_onto_a_concurrent_publication(self) -> None:
        git_command = wiki_publish.git_command
        with TemporaryDirectory() as directory:
            remote = Path(directory) / "wiki.git"
            seed = Path(directory) / "seed"
            git_command(["init", "--bare", str(remote)])
            git_command(["clone", str(remote), str(seed)])
            (seed / "Home.md").write_text("Existing home page\n", encoding="utf-8")
            git_command(["add", "Home.md"], seed)
            git_command(
                [
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "-m",
                    "Seed",
                ],
                seed,
            )
            git_command(["push", "origin", "HEAD"], seed)
            injected = False

            def push_concurrently(
                arguments: list[str],
                directory: Path | None = None,
                *,
                allow_failure: bool = False,
            ) -> subprocess.CompletedProcess[str]:
                nonlocal injected
                if arguments[0] == "push" and not injected:
                    injected = True
                    self.assertTrue(
                        wiki_publish.publish_wiki_pages(
                            str(remote),
                            {"Model-Radar.md": "New radar\n"},
                            author="Radar",
                            message="Update radar",
                        )
                    )
                    rejected = git_command(arguments, directory, allow_failure=True)
                    self.assertNotEqual(rejected.returncode, 0)
                    return rejected
                return git_command(arguments, directory, allow_failure=allow_failure)

            with patch.object(
                wiki_publish, "git_command", side_effect=push_concurrently
            ):
                self.assertTrue(
                    wiki_publish.publish_wiki_pages(
                        str(remote),
                        {"CPU-Offloading.md": "New offloading catalog\n"},
                        author="Offloading",
                        message="Update offloading",
                    )
                )

            self.assertTrue(injected)
            for page, content in (
                ("Home.md", "Existing home page\n"),
                ("Model-Radar.md", "New radar\n"),
                ("CPU-Offloading.md", "New offloading catalog\n"),
            ):
                self.assertEqual(
                    git_command(["show", f"HEAD:{page}"], remote).stdout, content
                )
            self.assertEqual(
                git_command(["rev-list", "--count", "HEAD"], remote).stdout.strip(), "3"
            )

    def test_ranking_guide_and_radar_are_published_together(self):
        operations = []

        def git(arguments, directory=None, *, allow_failure=False):
            operations.append(arguments)
            if arguments[0] == "clone":
                checkout = Path(arguments[-1])
                checkout.mkdir()
                (checkout / "Home.md").write_text("Existing home page")
                (checkout / "Model-Ranking.md").write_text("Old ranking guide")
            elif arguments[0] == "diff":
                self.assertEqual(
                    (directory / "Model-Radar.md").read_text(), "New radar page"
                )
                self.assertEqual(
                    (directory / "Model-Ranking.md").read_text(), "New ranking guide"
                )
                self.assertEqual(
                    (directory / "Home.md").read_text(), "Existing home page"
                )
                return subprocess.CompletedProcess(arguments, 1, "", "")
            return subprocess.CompletedProcess(arguments, 0, "", "")

        with patch.object(wiki_publish, "git_command", side_effect=git):
            wiki_publish.publish_wiki(
                "New radar page",
                "2026-12-10T10:34:37+00:00",
                ranking_markdown="New ranking guide",
            )
        self.assertIn(["add", "--", "Model-Radar.md", "Model-Ranking.md"], operations)
        self.assertEqual(operations[-1], ["push", "origin", "HEAD"])
        self.assertEqual(sum("commit" in operation for operation in operations), 1)

    def test_unchanged_radar_and_ranking_guide_are_not_pushed(self):
        operations = []

        def git(arguments, directory=None, *, allow_failure=False):
            operations.append(arguments)
            if arguments[0] == "clone":
                Path(arguments[-1]).mkdir()
            return subprocess.CompletedProcess(arguments, 0, "", "")

        with patch.object(wiki_publish, "git_command", side_effect=git):
            wiki_publish.publish_wiki(
                "Same radar page",
                "2026-12-10T10:34:37+00:00",
                ranking_markdown="Same ranking guide",
            )
        self.assertIn(["add", "--", "Model-Radar.md", "Model-Ranking.md"], operations)
        self.assertFalse(
            any(
                "commit" in operation or "push" in operation for operation in operations
            )
        )

    def test_failed_staged_diff_is_not_pushed(self):
        operations = []

        def git(arguments, directory=None, *, allow_failure=False):
            operations.append(arguments)
            if arguments[0] == "clone":
                Path(arguments[-1]).mkdir()
            return subprocess.CompletedProcess(
                arguments, 2 if arguments[0] == "diff" else 0, "", ""
            )

        with patch.object(wiki_publish, "git_command", side_effect=git):
            with self.assertRaisesRegex(RuntimeError, "staged wiki changes"):
                wiki_publish.publish_wiki("New page", "2026-12-07T06:00:00+00:00")
        self.assertFalse(any("push" in operation for operation in operations))


if __name__ == "__main__":
    unittest.main()
