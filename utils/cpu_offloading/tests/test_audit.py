import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Any

from utils.cpu_offloading.audit import (
    Declaration,
    Location,
    Operation,
    Snapshot,
    Sources,
    audit_adapter,
    audit_snapshot,
)
from utils.cpu_offloading.report import (
    ADAPTER_PAGE,
    OPERATION_PAGE,
    capability_rows,
    render_pages,
)

REVISION = "0" * 40
ALPHA = "hf_adapters/hf_alpha.py"
BETA = "hf_adapters/hf_beta.py"
HELPER = "hf_adapters/hf_common.py"


def read_request(path: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "name": "read_source",
        "call_id": path,
        "arguments": json.dumps({"path": path, "start": 1, "count": 10}),
    }


def answer(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message",
        "content": [{"type": "output_text", "text": json.dumps(data)}],
    }


def response(*outputs: dict[str, Any]) -> dict[str, Any]:
    return {"status": "completed", "output": list(outputs)}


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = Sources(
            REVISION,
            {
                ALPHA: "from hf_adapters.hf_common import compute\ndef forward():\n    return compute()\n",
                BETA: "def forward():\n    return 0\n",
                HELPER: "def compute():\n    return tensor.cpu().abs()\n",
                "hf_adapters/_adapter_registry.py": 'CONFIG_TO_ADAPTER_MODULE_NAMES: dict = {AlphaConfig: "hf_alpha"}\nARCH_TO_ADAPTER_MODULE_NAMES: dict = {"BetaModel": "hf_beta"}\n',
            },
        )

    def test_audit_reads_and_cites_shared_source(self) -> None:
        replies = iter(
            (
                response(read_request(ALPHA), read_request(HELPER)),
                response(
                    answer(
                        {
                            "status": "offloaded",
                            "note": "",
                            "operations": [
                                {
                                    "name": "torch.abs",
                                    "location": {"path": HELPER, "line": 2},
                                }
                            ],
                            "reviewed": [{"path": ALPHA, "line": 3}],
                        }
                    )
                ),
            )
        )

        def send(payload: dict[str, Any]) -> dict[str, Any]:
            self.assertFalse(payload["store"])
            for item in payload["input"]:
                if (
                    item.get("call_id") == HELPER
                    and item["type"] == "function_call_output"
                ):
                    self.assertIn("tensor.cpu().abs()", item["output"])
            return next(replies)

        declaration = audit_adapter(self.source, ALPHA, "test", send)
        self.assertEqual(
            declaration.operations, (Operation("torch.abs", Location(HELPER, 2)),)
        )
        self.assertEqual(self.source.adapters(), [ALPHA, BETA])
        self.assertEqual(
            self.source.dispatch_labels(),
            ({"hf_alpha": ("AlphaConfig",)}, {"hf_beta": ("BetaModel",)}),
        )

    def test_unread_or_out_of_scope_evidence_is_not_accepted(self) -> None:
        replies = iter(
            (
                response(read_request("../secret.txt")),
                response(
                    answer(
                        {
                            "status": "none",
                            "note": "",
                            "operations": [],
                            "reviewed": [{"path": ALPHA, "line": 2}],
                        }
                    )
                ),
            )
        )

        def send(payload: dict[str, Any]) -> dict[str, Any]:
            for item in payload["input"]:
                if item.get("type") == "function_call_output":
                    self.assertIn("Unknown path", item["output"])
            return next(replies)

        self.assertEqual(
            audit_adapter(self.source, ALPHA, "test", send).status, "unknown"
        )

    def test_all_unknown_does_not_replace_snapshot(self) -> None:
        def send(payload: dict[str, Any]) -> dict[str, Any]:
            return {"status": "incomplete"}

        with self.assertRaisesRegex(
            RuntimeError, "No adapter received a conclusive audit"
        ):
            audit_snapshot(self.source, "test", date(2026, 12, 21), send, workers=2)

    def test_round_trip_render_and_v2_rows_share_one_snapshot(self) -> None:
        location = Location(ALPHA, 2)
        snapshot = Snapshot(
            "2026-12-21",
            REVISION,
            "test",
            (
                Declaration(
                    ALPHA, "offloaded", (Operation("torch.abs", location),), (location,)
                ),
                Declaration(BETA, "none", reviewed=(Location(BETA, 1),)),
                Declaration(
                    "hf_adapters/hf_zeta.py", "unknown", note="dynamic dispatch"
                ),
            ),
            {"hf_alpha": ("AlphaConfig",)},
            {"hf_beta": ("BetaModel",)},
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "snapshot.json"
            snapshot.write(output)
            restored = Snapshot.read(output)
        self.assertEqual(restored, snapshot)
        pages = render_pages(restored)
        self.assertIn("No declared model offloads", pages[ADAPTER_PAGE])
        self.assertIn("Architecture: `BetaModel`", pages[ADAPTER_PAGE])
        self.assertIn("Unknown", pages[ADAPTER_PAGE])
        self.assertIn("| `torch.abs` | 1 |", pages[OPERATION_PAGE])
        rows = capability_rows(restored, 80, 2)
        self.assertEqual(
            [row["props"]["cpu_ops"] for row in rows], ['["torch.abs"]', "[]", "[]"]
        )
        self.assertEqual(
            [row["props"]["audit_status"] for row in rows],
            ["offloaded", "none", "unknown"],
        )
        self.assertTrue(all(row["props"]["adapter_count"] == "3" for row in rows))
        self.assertTrue(all(row["props"]["gha_run_attempt"] == "2" for row in rows))
