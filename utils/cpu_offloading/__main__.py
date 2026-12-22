"""Run, render, or publish a weekly source-only audit."""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

from utils.cpu_offloading.audit import (
    DEFAULT_MODEL,
    Snapshot,
    Sources,
    audit_snapshot,
    openai_request,
)
from utils.cpu_offloading.report import ingest, render_pages
from utils.hot_models.wiki_publish import WIKI_REPOSITORY, publish_wiki_pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "audit", help="Generate a snapshot and both previews without running models"
    )
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.add_argument(
        "--model", default=os.environ.get("CPU_OFFLOADING_AUDIT_MODEL") or DEFAULT_MODEL
    )
    audit.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        default=datetime.now(timezone.utc).date(),
    )
    audit.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    for command in ("render", "ingest", "publish"):
        subcommand = commands.add_parser(command)
        subcommand.add_argument("snapshot", type=Path)
        if command == "render":
            subcommand.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            parser.error("Set OPENAI_API_KEY to run the source audit")
        snapshot = audit_snapshot(
            Sources.load(Path.cwd()),
            args.model,
            args.snapshot_date,
            partial(openai_request, api_key),
            workers=args.workers,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        snapshot.write(args.output_dir / "snapshot.json")
    else:
        snapshot = Snapshot.read(args.snapshot)
    if args.command == "ingest":
        ingest(snapshot)
    elif args.command == "publish":
        publish_wiki_pages(
            f"https://github.com/{WIKI_REPOSITORY}.wiki.git",
            render_pages(snapshot),
            author="CPU Offloading Source Audit",
            message=f"Update declared CPU offloads ({snapshot.snapshot_date})",
        )
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, contents in render_pages(snapshot).items():
            (args.output_dir / name).write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
