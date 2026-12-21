"""Render the CPU Offloading wiki page from adapter source declarations."""

from __future__ import annotations

import argparse
import re
import tokenize
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Literal

from utils.hot_models.wiki_publish import WIKI_REPOSITORY, publish_wiki_pages

ROOT = Path(__file__).resolve().parents[1]
PAGE = "CPU-Offloading.md"
HEADER = "# CPU Offloading:"
END = "# End CPU Offloading"
ENTRY = re.compile(r"# - ([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
Status = Literal["Offloaded", "None", "Unknown", "Missing", "Malformed"]


@dataclass(frozen=True)
class Declaration:
    status: Status
    operators: tuple[str, ...] = ()
    error: str = ""


def discover_adapters(root: Path) -> list[Path]:
    adapter_dir = root / "hf_adapters"
    return sorted(
        path
        for path in (
            *adapter_dir.glob("hf_*.py"),
            adapter_dir / "laya_backend.py",
            adapter_dir / "ultralytics_yolo.py",
        )
        if path.is_file() and path.name != "hf_common.py"
    )


def parse_declaration(source: str) -> Declaration:
    comments: dict[int, str] = {}
    first_code_line: int | None = None
    try:
        for token in tokenize.generate_tokens(StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                if token.start[1] == 0:
                    comments[token.start[0]] = token.string.rstrip()
            elif first_code_line is None and token.type not in (
                tokenize.NL,
                tokenize.ENDMARKER,
            ):
                first_code_line = token.start[0]
    except (tokenize.TokenError, IndentationError):
        return Declaration("Malformed", error="could not tokenize source")

    starts = [line for line, comment in comments.items() if comment == HEADER]
    ends = [line for line, comment in comments.items() if comment == END]
    if not starts and not ends:
        return Declaration("Missing", error=f"expected {HEADER}")
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        return Declaration("Malformed", error="expected one matching header and footer")
    if first_code_line is not None and ends[0] >= first_code_line:
        return Declaration(
            "Malformed",
            error=f"place the block before the module docstring or code (line {first_code_line})",
        )

    entries = [comments.get(line, "") for line in range(starts[0] + 1, ends[0])]
    if entries == ["# - None"]:
        return Declaration("None")
    if entries == ["# - Unknown"]:
        return Declaration("Unknown")
    if not entries:
        return Declaration("Malformed", error="empty section; use None or Unknown")

    operators: set[str] = set()
    for line, entry in enumerate(entries, start=starts[0] + 1):
        match = ENTRY.fullmatch(entry)
        if match is None:
            return Declaration("Malformed", error=f"invalid entry at line {line}")
        operator = match[1]
        if operator in operators:
            return Declaration("Malformed", error=f"duplicate entry: {operator}")
        operators.add(operator)
    return Declaration("Offloaded", tuple(sorted(operators)))


def collect_declarations(root: Path) -> dict[str, Declaration]:
    return {
        path.relative_to(root).as_posix(): parse_declaration(
            path.read_text(encoding="utf-8")
        )
        for path in discover_adapters(root)
    }


def render_page(declarations: dict[str, Declaration]) -> str:
    counts = Counter(declaration.status for declaration in declarations.values())
    total = len(declarations)
    percentage = 100 * counts["None"] / total if total else 0.0
    incomplete = counts["Unknown"] + counts["Missing"] + counts["Malformed"]
    lines = [
        "# CPU Offloading",
        "",
        "Source-declared model computation intentionally run on CPU by an adapter or its shared patches.",
        "Includes optional model paths; excludes setup, host bookkeeping, ordinary generation",
        "policy after logits, and fallback internal to the Spyre backend.",
        "",
        f"- Total adapters: {total}",
        f"- Without CPU offloading: {counts['None']} ({percentage:.1f}%)",
        f"- With CPU offloading: {counts['Offloaded']}",
        f"- Unknown or invalid: {incomplete} ({counts['Unknown']} unknown, "
        f"{counts['Missing']} missing, {counts['Malformed']} malformed)",
        "",
        "| Adapter | CPU-offloaded operators or operations |",
        "| --- | --- |",
    ]
    for path, declaration in sorted(declarations.items()):
        adapter = Path(path).stem.removeprefix("hf_")
        url = f"https://github.com/{WIKI_REPOSITORY}/blob/main/{path}"
        detail = ", ".join(f"`{operator}`" for operator in declaration.operators)
        lines.append(f"| [{adapter}]({url}) | {detail or declaration.status} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="Push to the project wiki"
    )
    args = parser.parse_args()
    declarations = collect_declarations(ROOT)
    if not declarations:
        parser.error(f"No adapters found in {ROOT / 'hf_adapters'}")
    markdown = render_page(declarations)
    if not args.publish:
        print(markdown, end="")
        return
    changed = publish_wiki_pages(
        f"https://github.com/{WIKI_REPOSITORY}.wiki.git",
        {PAGE: markdown},
        author="CPU Offloading",
        message="Update CPU Offloading catalog",
    )
    print(
        "CPU Offloading wiki page updated"
        if changed
        else "CPU Offloading wiki page unchanged"
    )


if __name__ == "__main__":
    main()
