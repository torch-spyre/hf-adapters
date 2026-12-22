"""Render and persist one source-audit snapshot, never a runtime trace."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import PurePosixPath
from typing import Any

from utils.cpu_offloading.audit import Location, Snapshot
from utils.hot_models.wiki_publish import WIKI_REPOSITORY

ADAPTER_PAGE = "CPU-Offloading.md"
OPERATION_PAGE = "CPU-Offloading-by-Operation.md"
COMPONENT = "hf-adapters-source-audit"
TEST_TYPE = "model_support"
NAME = "cpu_offloading_declarations"


def source_link(label: str, revision: str, location: Location) -> str:
    return f"[{label}](https://github.com/{WIKI_REPOSITORY}/blob/{revision}/{location.path}#L{location.line})"


def wiki_link(label: str, filename: str) -> str:
    return f"[{label}](https://github.com/{WIKI_REPOSITORY}/wiki/{filename.removesuffix('.md')})"


def render_pages(snapshot: Snapshot) -> dict[str, str]:
    counts = Counter(item.status for item in snapshot.declarations)
    common = [
        "",
        f"Source-audit snapshot: **{snapshot.snapshot_date}** · adapter revision `{snapshot.revision[:12]}`.",
        "",
        "These are declared model offloads inferred from adapter code and shared helpers,",
        "not runtime observations. Unknown audits are not counted as having no offloads.",
        "",
        f"- Adapters: {len(snapshot.declarations)}",
        f"- With declared model offloads: {counts['offloaded']}",
        f"- No declared model offloads: {counts['none']}",
        f"- Unknown: {counts['unknown']}",
        "",
    ]
    by_adapter = [
        "# CPU Offloading",
        *common,
        wiki_link("Browse by operation", OPERATION_PAGE),
        "",
        "| Adapter | Configuration | Declared CPU-offloaded operators or operations |",
        "| --- | --- | --- |",
    ]
    by_operation = [
        "# CPU Offloading by Operation",
        *common,
        wiki_link("Browse by adapter", ADAPTER_PAGE),
        "",
        "Adapter counts are counts of declarations, not calls or CPU time.",
        "",
        "| Declared CPU-offloaded operation | Adapter count | Adapters |",
        "| --- | ---: | --- |",
    ]
    adapters_by_operation: dict[str, list[str]] = defaultdict(list)
    for declaration in sorted(snapshot.declarations, key=lambda item: item.adapter):
        module = PurePosixPath(declaration.adapter).stem
        name = module.removeprefix("hf_")
        adapter = source_link(name, snapshot.revision, Location(declaration.adapter, 1))
        labels = ", ".join(
            f"`{name}`" for name in snapshot.configurations.get(module, ())
        )
        if not labels and module in snapshot.architectures:
            labels = "Architecture: " + ", ".join(
                f"`{name}`" for name in snapshot.architectures[module]
            )
        for operation in declaration.operations:
            adapters_by_operation[operation.name].append(adapter)
        detail = ", ".join(
            source_link(f"`{operation.name}`", snapshot.revision, operation.location)
            for operation in declaration.operations
        ) or (
            "No declared model offloads" if declaration.status == "none" else "Unknown"
        )
        by_adapter.append(f"| {adapter} | {labels or '—'} | {detail} |")
    for name, adapters in sorted(
        adapters_by_operation.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        by_operation.append(f"| `{name}` | {len(adapters)} | {', '.join(adapters)} |")
    return {
        ADAPTER_PAGE: "\n".join(by_adapter) + "\n",
        OPERATION_PAGE: "\n".join(by_operation) + "\n",
    }


def capability_rows(
    snapshot: Snapshot, workflow_run: int, attempt: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for declaration in snapshot.declarations:
        row = {
            "subject": PurePosixPath(declaration.adapter).stem,
            "name": NAME,
            "status": "undetermined" if declaration.status == "unknown" else "passed",
            "backend": "",
            "props": {
                "snapshot_date": snapshot.snapshot_date,
                "source_revision": snapshot.revision,
                "audit_model": snapshot.model,
                "audit_status": declaration.status,
                "audit_evidence": json.dumps(
                    asdict(declaration), separators=(",", ":")
                ),
                "cpu_ops": json.dumps(
                    [item.name for item in declaration.operations],
                    separators=(",", ":"),
                ),
                "gha_run_id": str(workflow_run),
                "gha_run_attempt": str(attempt),
                "adapter_count": str(len(snapshot.declarations)),
            },
        }
        rows.append(row)
    return rows


def ingest(snapshot: Snapshot) -> None:
    from spyre_clickhouse_ingest import (
        get_client,
        insert_capabilities,
        run_id_of,
        target_database,
    )

    workflow_run, attempt = int(os.environ["GITHUB_RUN_ID"]), int(
        os.environ["GITHUB_RUN_ATTEMPT"]
    )
    database = target_database()
    if database != "spyre_v2":
        raise RuntimeError(
            "Weekly production source audits must use CLICKHOUSE_DB_V2=spyre_v2"
        )
    for key in ("CLICKHOUSE_V2_HOST", "CLICKHOUSE_V2_USER", "CLICKHOUSE_V2_PASSWORD"):
        if not os.environ.get(key):
            raise RuntimeError(f"{key} is not configured")
    run_id = run_id_of("gha", str(workflow_run), "x86_64", TEST_TYPE)
    if not run_id:
        raise RuntimeError("Could not derive an audit run ID")
    rows = capability_rows(snapshot, workflow_run, attempt)
    written = insert_capabilities(
        get_client(database=database),
        database,
        COMPONENT,
        run_id,
        TEST_TYPE,
        rows,
        arch="x86_64",
    )
    if written != len(rows):
        raise RuntimeError(f"Stored {written} of {len(rows)} source audit results")
