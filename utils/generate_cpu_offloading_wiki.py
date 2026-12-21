"""Render CPU Offloading wiki pages from adapter source declarations."""

from __future__ import annotations

import argparse
import ast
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
OPERATIONS_PAGE = "CPU-Offloading-by-Operation.md"
WIKI_URL = f"https://github.com/{WIKI_REPOSITORY}/wiki"
HEADER = "# CPU Offloading:"
END = "# End CPU Offloading"
ENTRY = re.compile(r"# - ([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
NON_REGISTRY_CONFIGURATIONS = {
    "hf_dspark_gemma4": ("Gemma4TextConfig",),
    "hf_dspark_granite": ("GraniteConfig",),
    "hf_dspark_qwen3": ("Qwen3Config",),
    "hf_gemma4_moe": ("Gemma4Config", "Gemma4TextConfig"),
    "hf_gemma4_vision": ("Gemma4VisionConfig",),
    "hf_mistral3_embed": ("Mistral3Config",),
    "hf_pixtral_vision": ("PixtralVisionConfig",),
    "hf_siglip_vision": ("SiglipVisionConfig",),
    "hf_xpress_qwen3": ("Qwen3Config",),
}
Status = Literal["Offloaded", "None", "Unknown", "Missing", "Malformed"]


@dataclass(frozen=True)
class Declaration:
    status: Status
    operators: tuple[str, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class AdapterMappings:
    configurations: dict[str, tuple[str, ...]]
    architectures: dict[str, tuple[str, ...]]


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


def collect_adapter_mappings(root: Path) -> AdapterMappings:
    """Read dispatch mappings without importing Transformers or the adapters."""
    configurations = {
        adapter: set(names) for adapter, names in NON_REGISTRY_CONFIGURATIONS.items()
    }
    architectures: dict[str, set[str]] = {}
    for filename in ("_adapter_registry.py", "auto_spyre_model.py"):
        path = root / "hf_adapters" / filename
        source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for statement in source.body:
            if not (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and isinstance(statement.value, ast.Dict)
            ):
                continue
            mapping = statement.target.id
            checkpoint_mapping = mapping == "CHECKPOINT_TO_ADAPTER_MODULE_NAMES"
            architecture_mapping = mapping == "ARCH_TO_ADAPTER_MODULE_NAMES"
            if not (
                checkpoint_mapping
                or architecture_mapping
                or mapping.endswith(
                    (
                        "CONFIG_TO_ADAPTER_MODULE_NAMES",
                        "CONFIG_TO_ADAPTER_MODULE_MAPPING",
                    )
                )
            ):
                continue
            for key, value in zip(statement.value.keys, statement.value.values):
                if checkpoint_mapping and isinstance(key, ast.Tuple):
                    key = key.elts[1]
                if isinstance(value, ast.Name):
                    adapter = value.id
                elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                    adapter = value.value
                else:
                    raise ValueError(
                        f"Unsupported adapter entry in {path}:{value.lineno}"
                    )
                if architecture_mapping:
                    if not (
                        isinstance(key, ast.Constant) and isinstance(key.value, str)
                    ):
                        raise ValueError(
                            f"Unsupported architecture entry for {adapter} in {path}"
                        )
                    architectures.setdefault(adapter, set()).add(key.value)
                elif isinstance(key, ast.Name):
                    configurations.setdefault(adapter, set()).add(key.id)
                else:
                    raise ValueError(
                        f"Unsupported configuration entry for {adapter} in {path}"
                    )
    return AdapterMappings(
        {adapter: tuple(sorted(names)) for adapter, names in configurations.items()},
        {adapter: tuple(sorted(names)) for adapter, names in architectures.items()},
    )


def adapter_link(path: str) -> str:
    adapter = Path(path).stem.removeprefix("hf_")
    return f"[{adapter}](https://github.com/{WIKI_REPOSITORY}/blob/main/{path})"


def render_page(declarations: dict[str, Declaration], mappings: AdapterMappings) -> str:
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
        f"[Browse by operation]({WIKI_URL}/{OPERATIONS_PAGE.removesuffix('.md')}).",
        "",
        f"- Total adapters: {total}",
        f"- Without CPU offloading: {counts['None']} ({percentage:.1f}%)",
        f"- With CPU offloading: {counts['Offloaded']}",
        f"- Unknown or invalid: {incomplete} ({counts['Unknown']} unknown, "
        f"{counts['Missing']} missing, {counts['Malformed']} malformed)",
        "",
        "Configurations come from adapter dispatch mappings and known component or special-case",
        "adapters. If no configuration class is listed, the table shows any registered architecture",
        "names instead. An em dash means neither is listed.",
        "",
        "| Adapter | Configuration | CPU-offloaded operators or operations |",
        "| --- | --- | --- |",
    ]
    for path, declaration in sorted(declarations.items()):
        module = Path(path).stem
        config_names = ", ".join(
            f"`{name}`" for name in mappings.configurations.get(module, ())
        )
        if not config_names:
            architecture_names = ", ".join(
                f"`{name}`" for name in mappings.architectures.get(module, ())
            )
            if architecture_names:
                config_names = f"Architecture: {architecture_names}"
        detail = ", ".join(f"`{operator}`" for operator in declaration.operators)
        lines.append(
            f"| {adapter_link(path)} | {config_names or '—'} | {detail or declaration.status} |"
        )
    return "\n".join(lines) + "\n"


def render_operations_page(declarations: dict[str, Declaration]) -> str:
    adapters_by_operation: dict[str, set[str]] = {}
    for path, declaration in declarations.items():
        for operation in declaration.operators:
            adapters_by_operation.setdefault(operation, set()).add(path)

    lines = [
        "# CPU Offloading by Operation",
        "",
        f"[Browse by adapter]({WIKI_URL}/{PAGE.removesuffix('.md')}).",
        "",
        "Adapter count is the number of distinct adapters that declare each offload,",
        "including optional paths. It does not measure runtime calls or CPU time.",
        "",
        f"- Distinct declared operations: {len(adapters_by_operation)}",
        "",
        "| CPU-offloaded operator or operation | Adapter count | Adapters |",
        "| --- | ---: | --- |",
    ]
    for operation, paths in sorted(
        adapters_by_operation.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        adapters = ", ".join(adapter_link(path) for path in sorted(paths))
        lines.append(f"| `{operation}` | {len(paths)} | {adapters} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--publish", action="store_true", help="Push both pages to the project wiki"
    )
    mode.add_argument(
        "--by-operation", action="store_true", help="Preview the operation-first page"
    )
    mode.add_argument(
        "--check", action="store_true", help="Fail on missing or malformed declarations"
    )
    args = parser.parse_args()
    declarations = collect_declarations(ROOT)
    if not declarations:
        parser.error(f"No adapters found in {ROOT / 'hf_adapters'}")
    if args.check:
        errors = [
            f"{path}: {declaration.status}: {declaration.error}"
            for path, declaration in declarations.items()
            if declaration.status in {"Missing", "Malformed"}
        ]
        if errors:
            details = "\n".join(errors)
            parser.exit(
                1,
                f"Invalid CPU Offloading declarations:\n{details}\n\n"
                "How to fix:\n"
                "  Ask your coding agent to use the generate-cpu-offloading skill\n"
                "  to audit each listed adapter and generate or fix its block.\n"
                "  Place it after any license header and before the docstring or code.\n"
                f"  Start with '{HEADER}', list one verified operation per '# - ' line,\n"
                f"  and finish with '{END}'. Use '# - None' only if no offloads were\n"
                "  found, or '# - Unknown' if the audit was inconclusive. Either must\n"
                "  be the sole entry.\n"
                "  Recheck locally: python -m utils.generate_cpu_offloading_wiki --check\n",
            )
        return
    if args.by_operation:
        print(render_operations_page(declarations), end="")
        return
    markdown = render_page(declarations, collect_adapter_mappings(ROOT))
    if not args.publish:
        print(markdown, end="")
        return
    changed = publish_wiki_pages(
        f"https://github.com/{WIKI_REPOSITORY}.wiki.git",
        {PAGE: markdown, OPERATIONS_PAGE: render_operations_page(declarations)},
        author="CPU Offloading",
        message="Update CPU Offloading catalog",
    )
    print(
        "CPU Offloading wiki pages updated"
        if changed
        else "CPU Offloading wiki pages unchanged"
    )


if __name__ == "__main__":
    main()
