from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
import unittest.mock
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from utils.obsolete_workarounds.audit import (
    Diff,
    Evidence,
    Finding,
    GitHub,
    Record,
    affected,
    covers,
    discover,
    issue_body,
    main,
    native_support,
    publish,
    read_sources,
    signals,
    write_reports,
)


def commit(repo: Path, files: dict[str, str], date: str, title: str) -> None:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run(
        ["git", "-C", str(repo), "add", "."], check=True, capture_output=True
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Audit tests",
            "-c",
            "user.email=audit@example.invalid",
            "commit",
            "-m",
            title,
        ],
        check=True,
        capture_output=True,
        env=os.environ | {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
    )


def candidate(operation: str = "embedding") -> Finding:
    helper = Evidence(
        "hf_adapters/_shared.py",
        3,
        "embed_noise_block",
        "def embed_noise_block(model: object, ids: object) -> object:\n    return F.embedding(ids.cpu(), model.weight_cpu)",
    )
    caller = Evidence("hf_adapters/hf_test.py", 2, "_run_forward", "")
    return Finding(
        operation,
        "cpu-embedding",
        [helper],
        {"hf_test": caller},
        ["a" * 40],
        [Evidence("torch_spyre/ops/eager.py", 1, "aten.embedding", "")],
        [
            {
                "sha": "b" * 40,
                "title": "Enable embedding",
                "url": "https://github.com/torch-spyre/torch-spyre/commit/" + "b" * 40,
            }
        ],
    )


class RepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.adapters = Path(self.temp.name) / "adapters"
        self.backend = Path(self.temp.name) / "backend"
        for repo in (self.adapters, self.backend):
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
        commit(
            self.adapters,
            {
                "hf_adapters/_shared.py": "import torch.nn.functional as F\ndef embed_noise_block(model: object, ids: object) -> object:\n    return F.embedding(ids.cpu(), model.weight_cpu)\n",
                "hf_adapters/hf_test.py": "from hf_adapters._shared import embed_noise_block as embed\ndef _run_forward(model: object, ids: object) -> object:\n    return embed(model, ids)\n",
                "hf_adapters/hf_transitive.py": "from hf_adapters import hf_test\n_run_forward = hf_test._run_forward\n",
                "hf_adapters/hf_import_only.py": "from hf_adapters._shared import embed_noise_block\n",
            },
            "2020-01-01T00:00:00Z",
            "Add CPU embedding workaround",
        )
        commit(
            self.backend,
            {
                "torch_spyre/ops/eager.py": "COMPILED_OPS = []\n",
                "torch_spyre/_inductor/decompositions.py": "",
                "torch_spyre/_inductor/lowering.py": "",
            },
            "2019-01-01T00:00:00Z",
            "Initialize backend",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def enable(self) -> None:
        commit(
            self.backend,
            {"torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.embedding.default]\n"},
            "2021-01-01T00:00:00Z",
            "Enable native embedding",
        )

    def test_discovers_later_support_and_transitive_runtime_callers(self) -> None:
        self.enable()
        findings = discover(self.adapters, "HEAD", self.backend, "HEAD")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].adapters, ["hf_test", "hf_transitive"])
        self.assertEqual(findings[0].changes[0]["title"], "Enable native embedding")

    def test_committed_source_ignores_dirty_working_tree(self) -> None:
        self.enable()
        (self.adapters / "hf_adapters/_shared.py").write_text("invalid dirty python")
        self.assertEqual(len(discover(self.adapters, "HEAD", self.backend, "HEAD")), 1)

    def test_imports_alone_and_nonpublic_aliases_do_not_count(self) -> None:
        sources = read_sources(self.adapters, "HEAD")
        self.assertEqual(
            set(affected(sources, {"hf_adapters._shared.embed_noise_block"})),
            {"hf_test", "hf_transitive"},
        )

    def test_missing_native_registration_is_rejected(self) -> None:
        self.assertEqual(discover(self.adapters, "HEAD", self.backend, "HEAD"), [])

    def test_old_native_support_without_later_relevant_change_is_rejected(self) -> None:
        commit(
            self.backend,
            {"torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.embedding.default]\n"},
            "2019-02-01T00:00:00Z",
            "Enable embedding",
        )
        commit(
            self.backend,
            {"torch_spyre/_inductor/lowering.py": "# fix an unrelated operator\n"},
            "2021-02-01T00:00:00Z",
            "Fix unrelated lowering",
        )
        self.assertEqual(discover(self.adapters, "HEAD", self.backend, "HEAD"), [])

    def test_registrations_are_ast_evidence_not_comments(self) -> None:
        commit(
            self.backend,
            {
                "torch_spyre/ops/eager.py": "# aten.embedding.default\nCOMPILED_OPS = []\n",
                "torch_spyre/_inductor/decompositions.py": "@ordinary_decorator\ndef first() -> None:\n    pass\n@register_spyre_decompositions([torch.ops.aten.layer_norm.default])\ndef native(x: object) -> object:\n    return x\n",
            },
            "2021-01-01T00:00:00Z",
            "Enable layer norm",
        )
        native = native_support(self.backend, "HEAD")
        self.assertNotIn("embedding", native)
        self.assertIn("layer_norm", native)

    def test_manual_keep_mask_detected_from_actual_multiplication(self) -> None:
        commit(
            self.adapters,
            {
                "hf_adapters/hf_mask.py": "def _prefill_forward(inputs: object, keep: object) -> object:\n    # masked_fill_ unsupported\n    return inputs * keep\n"
            },
            "2020-01-02T00:00:00Z",
            "Add keep-mask workaround",
        )
        fn = read_sources(self.adapters, "HEAD").functions[
            "hf_adapters.hf_mask._prefill_forward"
        ]
        self.assertEqual(signals(fn), [("masked_fill", "keep-mask", 3)])

    def test_preview_end_to_end_has_no_writes(self) -> None:
        self.enable()
        client = PublishingClient()
        output = Path(self.temp.name) / "report"
        with (
            patch.dict(os.environ, {"GH_TOKEN": "test"}),
            patch("utils.obsolete_workarounds.audit.GitHub", return_value=client),
        ):
            self.assertEqual(
                main(
                    [
                        "--adapters-repo",
                        str(self.adapters),
                        "--spyre-repo",
                        str(self.backend),
                        "--output-dir",
                        str(output),
                    ]
                ),
                0,
            )
        self.assertEqual(client.created, [])
        value = json.loads((output / "findings.json").read_text())
        self.assertEqual(value[0]["adapter_count"], 2)

    def test_groups_matrix_conv1d_across_three_adapters(self) -> None:
        commit(
            self.adapters,
            {
                f"hf_adapters/hf_conv{i}.py": (
                    "def causal_conv(x: object, shift: object) -> object:\n"
                    "    return shift @ x\n"
                    "def _run_forward(x: object, shift: object) -> object:\n"
                    "    return causal_conv(x, shift)\n"
                )
                for i in range(3)
            },
            "2020-01-02T00:00:00Z",
            "Add shift-matrix convolution",
        )
        commit(
            self.backend,
            {
                "torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.convolution.default]\n# conv1d\n"
            },
            "2021-01-01T00:00:00Z",
            "Enable native conv1d",
        )
        findings = discover(self.adapters, "HEAD", self.backend, "HEAD")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, "manual-conv1d")
        self.assertEqual(findings[0].adapters, ["hf_conv0", "hf_conv1", "hf_conv2"])

    def test_groups_keep_mask_across_two_adapters(self) -> None:
        commit(
            self.adapters,
            {
                f"hf_adapters/hf_mask{i}.py": (
                    "def _prefill_forward(inputs: object, keep: object) -> object:\n"
                    "    # masked_fill_ unsupported\n"
                    "    return inputs * keep\n"
                )
                for i in range(2)
            },
            "2020-01-02T00:00:00Z",
            "Add image-token keep masks",
        )
        commit(
            self.backend,
            {"torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.masked_fill.Scalar]\n"},
            "2021-01-01T00:00:00Z",
            "Enable native masked_fill",
        )
        findings = discover(self.adapters, "HEAD", self.backend, "HEAD")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].adapters, ["hf_mask0", "hf_mask1"])

    def test_matrix_rope_sum_rewrite_detected(self) -> None:
        commit(
            self.adapters,
            {
                "hf_adapters/_rope.py": (
                    "def apply_rope_matmul(x: object, matrix: object) -> object:\n"
                    "    return (x * matrix).sum(-1)\n"
                )
            },
            "2020-01-02T00:00:00Z",
            "Add matrix RoPE",
        )
        fn = read_sources(self.adapters, "HEAD").functions[
            "hf_adapters._rope.apply_rope_matmul"
        ]
        # The trigger is the rewritten sum, not the ``def`` line.
        self.assertEqual(signals(fn), [("cos", "matrix-rope", 2)])

    def test_signature_only_edit_does_not_hide_earlier_rewrite(self) -> None:
        helper: str = (
            "import torch\n"
            "def manual_layernorm({sig}):\n"
            "    mean = x.mean(-1, keepdim=True)\n"
            "    return (x - mean) * torch.rsqrt(x.var(-1) + 1e-5)\n"
            "def _run_forward(x: object) -> object:\n"
            "    return manual_layernorm(x)\n"
        )
        commit(
            self.adapters,
            {"hf_adapters/hf_ln.py": helper.format(sig="x")},
            "2020-01-02T00:00:00Z",
            "Add manual LayerNorm",
        )
        commit(
            self.backend,
            {"torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.layer_norm.default]\n"},
            "2021-01-01T00:00:00Z",
            "Enable native layer_norm",
        )
        commit(
            self.adapters,
            {"hf_adapters/hf_ln.py": helper.format(sig="x: object") + ""},
            "2022-01-01T00:00:00Z",
            "Add type hints",
        )
        findings = discover(self.adapters, "HEAD", self.backend, "HEAD")
        kinds = [f.kind for f in findings]
        self.assertIn("manual-layernorm", kinds)

    def test_cpu_image_scatter_detected_from_indexed_assignment(self) -> None:
        commit(
            self.adapters,
            {
                "hf_adapters/hf_scatter.py": (
                    "def _run_forward(features: object, mask: object, additive: object) -> object:\n"
                    "    # Stock masked_scatter is unsupported\n"
                    "    features = features.to('cpu')\n"
                    "    additive[mask] = features\n"
                    "    return additive\n"
                )
            },
            "2020-01-02T00:00:00Z",
            "Add CPU image scatter",
        )
        commit(
            self.backend,
            {
                "torch_spyre/ops/eager.py": "COMPILED_OPS = [aten.masked_scatter.default]\n"
            },
            "2021-01-01T00:00:00Z",
            "Enable masked_scatter",
        )
        findings = discover(self.adapters, "HEAD", self.backend, "HEAD")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, "cpu-image-scatter")

    def test_publish_timestamp_precedes_initial_inventory(self) -> None:
        self.enable()
        client = PublishingClient()
        order: list[str] = []

        def timestamp(pattern: str) -> str:
            order.append("timestamp")
            return "2026-01-01T00:00:00Z"

        def inventory(since: str | None = None) -> list[Record]:
            order.append("inventory")
            return []

        with (
            patch.dict(os.environ, {"GH_TOKEN": "test"}),
            patch("utils.obsolete_workarounds.audit.GitHub", return_value=client),
            patch("utils.obsolete_workarounds.audit.datetime") as date,
            patch.object(client, "inventory", side_effect=inventory),
            patch("utils.obsolete_workarounds.audit.publish") as publisher,
        ):
            date.now.return_value.strftime.side_effect = timestamp
            main(
                [
                    "--adapters-repo",
                    str(self.adapters),
                    "--spyre-repo",
                    str(self.backend),
                    "--output-dir",
                    str(Path(self.temp.name) / "report"),
                    "--publish",
                ]
            )
        self.assertEqual(order, ["timestamp", "inventory"])
        self.assertEqual(publisher.call_args.args[-1], "2026-01-01T00:00:00Z")

    def test_incomplete_inventory_aborts_before_any_writes(self) -> None:
        self.enable()
        client = PublishingClient()
        with (
            patch.dict(os.environ, {"GH_TOKEN": "test"}),
            patch("utils.obsolete_workarounds.audit.GitHub", return_value=client),
            patch.object(client, "inventory", side_effect=ValueError("Incomplete")),
            patch("utils.obsolete_workarounds.audit.publish") as publisher,
        ):
            with self.assertRaises(ValueError):
                main(
                    [
                        "--adapters-repo",
                        str(self.adapters),
                        "--spyre-repo",
                        str(self.backend),
                        "--output-dir",
                        str(Path(self.temp.name) / "report"),
                        "--publish",
                    ]
                )
        publisher.assert_not_called()
        self.assertEqual(client.created, [])


class CoverageTests(unittest.TestCase):
    def test_existing_issue_all_states_and_pr_draft_closed_merged(self) -> None:
        for state in ("open", "closed"):
            for is_pr in (False, True):
                record = Record(
                    1, 1, "url", state, "Native embedding in hf_test", is_pr
                )
                self.assertTrue(covers(record, candidate(), 920))

    def test_comments_can_establish_existing_scope(self) -> None:
        record = Record(
            1,
            1,
            "url",
            "open",
            "Unrelated title\ncomment: replace embed_noise_block embedding",
            False,
        )
        self.assertTrue(covers(record, candidate(), 920))

    def test_closed_pr_diff_covers_renamed_title(self) -> None:
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Cleanup",
            True,
            [Diff("hf_adapters/_shared.py", "-def embed_noise_block():")],
        )
        self.assertTrue(covers(record, candidate(), 920))

    def test_unknown_relevant_diff_is_conservatively_covered(self) -> None:
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Cleanup",
            True,
            [Diff("hf_adapters/_shared.py", None)],
        )
        self.assertTrue(covers(record, candidate(), 920))

    def test_original_adapter_pr_does_not_cover_later_removal(self) -> None:
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Add hf_test adapter\n\nNative embedding is unsupported; embed_noise_block stages weights on CPU.",
            True,
            [
                Diff(
                    "hf_adapters/_shared.py",
                    "+def embed_noise_block():\n+    return F.embedding(ids.cpu(), weight_cpu)",
                )
            ],
        )
        self.assertFalse(covers(record, candidate(), 920))

    def test_unrelated_helper_signature_or_context_change_is_not_removal(self) -> None:
        for patch_text in (
            "@@ def embed_noise_block():\n-    unrelated = 1\n+    unrelated = 2",
            "-def embed_noise_block(model, ids):\n+def embed_noise_block(model: object, ids: object) -> object:",
        ):
            record = Record(
                1,
                1,
                "url",
                "closed",
                "Add type hints",
                True,
                [Diff("hf_adapters/_shared.py", patch_text)],
            )
            self.assertFalse(covers(record, candidate(), 920))

    def test_native_replacement_diff_covers_without_proposal_title(self) -> None:
        finding = candidate()
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Device fix",
            True,
            [
                Diff(
                    "hf_adapters/_shared.py",
                    "@@ def embed_noise_block(model, ids):\n-    return F.embedding(ids.cpu(), model.weight_cpu)\n+    return F.embedding(ids, model.weight)",
                )
            ],
        )
        self.assertTrue(covers(record, finding, 920))

    def test_incidental_operator_and_adapter_issue_is_not_a_proposal(self) -> None:
        record = Record(
            1, 1, "url", "open", "Add hf_test\n\nUses CPU embedding for now.", False
        )
        self.assertFalse(covers(record, candidate(), 920))

    def test_unrelated_operator_or_adapter_does_not_cover(self) -> None:
        for text in ("embedding in hf_other", "linear in hf_test", "unrelated cleanup"):
            self.assertFalse(
                covers(Record(1, 1, "url", "open", text, False), candidate(), 920)
            )
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Cleanup",
            True,
            [Diff("hf_adapters/_shared.py", "+def other_embedding():")],
        )
        self.assertFalse(covers(record, candidate(), 920))

    def test_parent_is_not_its_own_migration_owner(self) -> None:
        self.assertFalse(
            covers(
                Record(920, 1, "url", "open", "embedding hf_test", False),
                candidate(),
                920,
            )
        )

    def test_generated_issue_covers_only_its_own_marked_finding(self) -> None:
        first = candidate()
        second = candidate()
        second.helpers[0] = Evidence(
            "hf_adapters/_other.py", 3, "embed_other_block", "def embed_other_block():"
        )
        self.assertNotEqual(first.key, second.key)
        body = issue_body(first, "torch-spyre/hf-adapters", "a" * 40, "b" * 40, 920, "")
        record = Record(1000, 500, "url", "open", "title\n" + body, False)
        self.assertTrue(covers(record, first, 920))
        self.assertFalse(covers(record, second, 920))

    def test_generic_entry_point_symbol_needs_exact_code_removal(self) -> None:
        finding = candidate()
        finding.helpers[0] = Evidence(
            "hf_adapters/hf_test.py", 2, "_run_forward", "def _run_forward():"
        )
        for patch_text in (
            "-    # run forward on CPU\n+    pass",
            "-    x = 1  # _run_forward stages on CPU\n+    x = 2",
        ):
            record = Record(
                1,
                1,
                "url",
                "closed",
                "Cleanup",
                True,
                [Diff("hf_adapters/hf_test.py", patch_text)],
            )
            self.assertFalse(covers(record, finding, 920))
        prose = Record(1, 1, "url", "open", "Remove the run forward hack", False)
        self.assertFalse(covers(prose, finding, 920))

    def test_caller_file_without_patch_does_not_cover(self) -> None:
        record = Record(
            1,
            1,
            "url",
            "closed",
            "Large refactor",
            True,
            [Diff("hf_adapters/hf_test.py", None)],
        )
        self.assertFalse(covers(record, candidate(), 920))

    def test_issue_body_quotes_code_and_titles_literally(self) -> None:
        finding = candidate()
        finding.helpers[0] = Evidence(
            "hf_adapters/_shared.py",
            3,
            "embed_noise_block",
            "@torch.compile(dynamic=False)\ndef embed_noise_block():\n    # see #2927, ```\n    return x",
        )
        finding.changes[0]["title"] = "Enable embedding @someone (#123)"
        body = issue_body(
            finding, "torch-spyre/hf-adapters", "a" * 40, "b" * 40, 920, ""
        )
        self.assertIn("````python\n@torch.compile(dynamic=False)\n", body)
        self.assertIn("    return x\n````", body)
        self.assertIn("`Enable embedding @someone (#123)`", body)
        self.assertNotIn("> @torch", body)

    def test_identity_is_stable_across_line_and_revision_changes(self) -> None:
        first = candidate()
        second = candidate()
        second.helpers[0] = Evidence(
            first.helpers[0].file, 99, first.helpers[0].symbol, "different text"
        )
        self.assertEqual(first.key, second.key)
        self.assertTrue(
            covers(Record(2, 2, "url", "closed", first.marker, False), second, 920)
        )


class PublishingClient(GitHub):
    def __init__(self) -> None:
        super().__init__("test", "torch-spyre/hf-adapters")
        self.created: list[dict[str, object]] = []
        self.attached: list[int] = []
        self.updates: list[Record] = []
        self.parent_state = "open"
        self.fail_attach = False

    def request(
        self, path: str, method: str = "GET", payload: dict[str, object] | None = None
    ) -> object:
        if path == "issues/920":
            return {"state": self.parent_state}
        if path == "issues" and method == "POST" and payload is not None:
            self.created.append(payload)
            return {
                "id": 500,
                "number": 1000,
                "html_url": "https://github.com/torch-spyre/hf-adapters/issues/1000",
            }
        raise AssertionError(f"Unexpected API call: {method} {path}")

    def pages(self, path: str) -> list[dict[str, object]]:
        if path == "issues/920/sub_issues":
            return [{"id": value} for value in self.attached]
        raise AssertionError(path)

    def inventory(self, since: str | None = None) -> list[Record]:
        return self.updates

    def attach(self, parent: int, issue_id: int) -> None:
        if self.fail_attach:
            raise RuntimeError("Attachment failed")
        self.attached.append(issue_id)


class PublisherTests(unittest.TestCase):
    def run_publish(
        self,
        client: PublishingClient,
        finding: Finding,
        records: list[Record] | None = None,
    ) -> list[str]:
        saved: list[str] = []

        def save() -> None:
            saved.append(finding.issue_url or "")

        publish(
            [finding], records or [], client, 920, "a" * 40, "b" * 40, "run-url", save
        )
        return saved

    def test_creates_and_natively_attaches_new_issue(self) -> None:
        client = PublishingClient()
        finding = candidate()
        saved = self.run_publish(client, finding)
        self.assertEqual(len(client.created), 1)
        self.assertEqual(client.attached, [500])
        self.assertEqual(saved[0], finding.issue_url)
        self.assertIn(finding.marker, str(client.created[0]["body"]))
        self.assertIn("Spyre validation pending", str(client.created[0]["body"]))

    def test_existing_closed_issue_or_pr_prevents_creation(self) -> None:
        for is_pr in (False, True):
            client = PublishingClient()
            finding = candidate()
            self.run_publish(
                client,
                finding,
                [
                    Record(
                        3,
                        3,
                        "covered-url",
                        "closed",
                        "Retire CPU embedding in hf_test",
                        is_pr,
                    )
                ],
            )
            self.assertEqual(client.created, [])
            self.assertEqual(client.attached, [])
            self.assertEqual(finding.coverage, ["covered-url"])

    def test_new_issue_created_after_initial_snapshot_is_rechecked(self) -> None:
        client = PublishingClient()
        client.updates = [
            Record(3, 3, "late-url", "open", "Retire CPU embedding in hf_test", False)
        ]
        self.run_publish(client, candidate())
        self.assertEqual(client.created, [])

    def test_partial_attachment_failure_is_repaired_without_duplicate(self) -> None:
        client = PublishingClient()
        client.fail_attach = True
        finding = candidate()
        with self.assertRaises(RuntimeError):
            self.run_publish(client, finding)
        body = str(client.created[0]["body"])
        self.assertIsNotNone(finding.issue_url)
        retry = PublishingClient()
        self.run_publish(
            retry, candidate(), [Record(1000, 500, "existing-url", "open", body, False)]
        )
        self.assertEqual(retry.created, [])
        self.assertEqual(retry.attached, [500])

    def test_already_attached_own_issue_is_idempotent(self) -> None:
        client = PublishingClient()
        client.attached = [500]
        finding = candidate()
        body = issue_body(finding, client.repository, "a" * 40, "b" * 40, 920, "")
        self.run_publish(
            client, finding, [Record(1000, 500, "existing-url", "open", body, False)]
        )
        self.assertEqual(client.created, [])
        self.assertEqual(client.attached, [500])

    def test_refresh_window_advances_between_findings(self) -> None:
        client = PublishingClient()
        windows: list[str | None] = []

        def inventory(since: str | None = None) -> list[Record]:
            windows.append(since)
            return []

        stamps = iter(["t1", "t2", "t3"])
        with (
            patch.object(client, "inventory", side_effect=inventory),
            patch(
                "utils.obsolete_workarounds.audit.utc_now",
                side_effect=lambda: next(stamps),
            ),
        ):
            publish(
                [candidate(), candidate("linear")],
                [],
                client,
                920,
                "a" * 40,
                "b" * 40,
                "",
                lambda: None,
                "t0",
            )
        self.assertEqual(windows, ["t0", "t1"])

    def test_closed_parent_stops_publication(self) -> None:
        client = PublishingClient()
        client.parent_state = "closed"
        with self.assertRaises(ValueError):
            self.run_publish(client, candidate())
        self.assertEqual(client.created, [])

    def test_ranking_and_report_records_exclusions(self) -> None:
        first, second = candidate(), candidate("linear")
        first.callers["hf_second"] = Evidence(
            "hf_adapters/hf_second.py", 2, "forward", ""
        )
        second.coverage = ["existing-url"]
        with tempfile.TemporaryDirectory() as directory:
            write_reports(Path(directory), [first, second], "a" * 40, "b" * 40, 12)
            report = (Path(directory) / "report.md").read_text()
            self.assertIn("Covered: existing-url", report)
            self.assertIn("Checked 12", report)


class ApiTests(unittest.TestCase):
    def test_post_failure_is_never_retried(self) -> None:
        error = urllib.error.HTTPError("url", 503, "unavailable", Message(), None)
        with patch("urllib.request.urlopen", side_effect=error) as opener:
            client = GitHub("test", "torch-spyre/hf-adapters", opener=opener)
            with self.assertRaises(urllib.error.HTTPError):
                client.request("issues", "POST", {"title": "candidate"})
        self.assertEqual(opener.call_count, 1)

    def rate_limited(
        self, code: int, headers: dict[str, str]
    ) -> urllib.error.HTTPError:
        message = Message()
        for key, value in headers.items():
            message[key] = value
        return urllib.error.HTTPError("url", code, "limited", message, None)

    def test_rate_limit_waits_for_reset_then_succeeds(self) -> None:
        for code, headers, expected in (
            (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1100"}, 101.0),
            (429, {"retry-after": "30"}, 31.0),
        ):
            ok = unittest.mock.MagicMock()
            ok.__enter__.return_value = ok
            ok.read.return_value = b"{}"
            opener = unittest.mock.MagicMock(
                side_effect=[self.rate_limited(code, headers), ok]
            )
            slept: list[float] = []
            client = GitHub(
                "test",
                "torch-spyre/hf-adapters",
                opener=opener,
                sleep=slept.append,
                clock=lambda: 1000.0,
            )
            # Rejected-for-rate-limit writes were never processed: safe to resend.
            self.assertEqual(client.request("issues", "POST", {"title": "x"}), {})
            self.assertEqual(slept, [expected])
            self.assertEqual(opener.call_count, 2)

    def test_permission_403_is_not_retried(self) -> None:
        opener = unittest.mock.MagicMock(side_effect=self.rate_limited(403, {}))
        client = GitHub("test", "torch-spyre/hf-adapters", opener=opener)
        with self.assertRaises(urllib.error.HTTPError):
            client.request("issues/1")
        self.assertEqual(opener.call_count, 1)

    def test_truncated_pr_file_inventory_is_rejected(self) -> None:
        client = GitHub("test", "torch-spyre/hf-adapters")
        item = {"number": 1, "pull_request": {}, "comments": 0}
        files = [{"filename": f"file{i}.py", "patch": "diff"} for i in range(3000)]
        with patch.object(client, "pages", side_effect=[[item], files]):
            with self.assertRaisesRegex(ValueError, "truncated"):
                client.inventory()

    def test_pagination_includes_every_page_and_closed_draft_records(self) -> None:
        client = GitHub("test", "torch-spyre/hf-adapters")
        full = [
            {
                "number": n,
                "id": n,
                "state": "closed",
                "title": "old",
                "html_url": "url",
                "comments": 0,
            }
            for n in range(1, 101)
        ]
        draft = {
            "number": 101,
            "id": 101,
            "state": "open",
            "title": "draft",
            "html_url": "url",
            "comments": 1,
            "pull_request": {},
            "draft": True,
        }
        responses: list[object] = [
            full,
            [draft],
            [{"body": "comment evidence"}],
            [{"filename": "file.py", "patch": "diff"}],
        ]
        with patch.object(client, "request", side_effect=responses) as request:
            records = client.inventory()
        self.assertEqual(len(records), 101)
        self.assertTrue(records[-1].is_pr)
        self.assertIn("comment evidence", records[-1].text)
        self.assertIn("state=all", request.call_args_list[0].args[0])
        self.assertIn("page=2", request.call_args_list[1].args[0])

    def test_malformed_inventory_fails_instead_of_publishing(self) -> None:
        client = GitHub("test", "torch-spyre/hf-adapters")
        with patch.object(client, "request", return_value={"message": "incomplete"}):
            with self.assertRaises(ValueError):
                client.inventory()

    def test_schema_fallback_for_subissue_id(self) -> None:
        client = GitHub("test", "torch-spyre/hf-adapters")
        error = urllib.error.HTTPError(
            "url",
            422,
            "schema",
            Message(),
            io.BytesIO(b"missing required key: issue_id"),
        )
        with patch.object(client, "request", side_effect=[error, {}]) as request:
            client.attach(920, 500)
        self.assertEqual(request.call_args_list[0].args[-1], {"sub_issue_id": 500})
        self.assertEqual(request.call_args_list[1].args[-1], {"issue_id": 500})

    def test_other_attachment_rejections_are_not_retried(self) -> None:
        client = GitHub("test", "torch-spyre/hf-adapters")
        error = urllib.error.HTTPError(
            "url",
            422,
            "existing parent",
            Message(),
            io.BytesIO(b"already has a parent"),
        )
        with patch.object(client, "request", side_effect=error) as request:
            with self.assertRaises(urllib.error.HTTPError):
                client.attach(920, 500)
        self.assertEqual(request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
