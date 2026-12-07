import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import wiki_publish
from test_hot_models import saved_report


class WikiPublishTests(unittest.TestCase):
    def test_execution_and_data_timestamps_are_distinct(self):
        report = saved_report(1)
        report["last_executed_at"] = "2026-12-08T06:12:34+00:00"
        markdown = wiki_publish.render_wiki_page(report)
        self.assertIn("**Last execution:** 2026-12-08 06:12:34 UTC", markdown)
        self.assertIn(
            "**Hugging Face data collected:** 2026-12-07 00:00:00 UTC", markdown
        )

    def test_untrusted_cells_do_not_break_the_markdown_table(self):
        report = saved_report(1)
        row = report["top_models"][0]
        row["purpose"] = "<script>bad</script> | line\nnext [link](https://example.com)"
        row["additional_info"] = "text | with | pipes"
        markdown = wiki_publish.render_wiki_page(report)
        table = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertEqual(len(table), 3)
        self.assertTrue(
            all(line.count("|") == len(wiki_publish.WIKI_COLUMNS) + 1 for line in table)
        )
        self.assertNotIn("<script>", markdown)
        self.assertIn("&lt;script&gt;", markdown)
        self.assertIn("&#124;", markdown)
        self.assertIn("\\[link\\]", markdown)

    def test_architecture_vectors_and_unknown_multimodality(self):
        self.assertEqual(
            wiki_publish.model_cell(
                {"model_type": "embedding", "embedding_vector_type": "multi-vector"},
                "architecture_or_vectors",
            ),
            "multi-vector",
        )
        self.assertEqual(
            wiki_publish.model_cell(
                {"model_type": "generative", "architecture": "MoE"},
                "architecture_or_vectors",
            ),
            "MoE",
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
