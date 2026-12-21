from pathlib import Path

import pytest

from utils.generate_cpu_offloading_wiki import (
    END,
    HEADER,
    ROOT,
    Declaration,
    Status,
    collect_declarations,
    discover_adapters,
    parse_declaration,
    render_page,
)


@pytest.mark.parametrize(
    ("source", "status"),
    [
        (f"{HEADER}\n# - None\n{END}\n", "None"),
        (f"{HEADER}\n# - Unknown\n{END}\n", "Unknown"),
        (
            f'# License\n\n{HEADER}\n# - None\n{END}\n\n"""Module docstring."""\nimport torch\n',
            "None",
        ),
        ('"""# CPU Offloading:\n# - None\n# End CPU Offloading\n"""', "Missing"),
        ("", "Missing"),
        (f"{HEADER}\n{END}\n", "Malformed"),
        (f"{HEADER}\n# - torch.topk\n", "Malformed"),
        (f"{HEADER}\n# - None\n\n{END}\n", "Malformed"),
        (f"{HEADER}\n# torch.topk\n{END}\n", "Malformed"),
        (f"{HEADER}\n# - torch.topk\n# - torch.topk\n{END}\n", "Malformed"),
        (f"{HEADER}\n# - Unknown\n# - torch.topk\n{END}\n", "Malformed"),
        (f"{HEADER}\n# - None\n{END}\n{HEADER}\n# - None\n{END}\n", "Malformed"),
    ],
)
def test_parse_declaration_status(source: str, status: Status) -> None:
    declaration = parse_declaration(source)
    assert declaration.status == status
    assert bool(declaration.error) == (status in {"Missing", "Malformed"})


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("import torch\n\n", ""),
        ('"""Module docstring."""\n', ""),
        ("def forward():\n    result = None\n", "    return result\n"),
        ("result = (\n", "    None\n)\n"),
    ],
)
def test_declaration_must_precede_code(prefix: str, suffix: str) -> None:
    declaration = parse_declaration(f"{prefix}{HEADER}\n# - None\n{END}\n{suffix}")
    assert declaration.status == "Malformed"
    assert declaration.error == (
        "place the block before the module docstring or code (line 1)"
    )


def test_parse_operators_in_sorted_order() -> None:
    assert parse_declaration(
        f"{HEADER}\n# - torch.topk\n# - torch.nn.functional.linear\n{END}\n"
    ) == Declaration("Offloaded", ("torch.nn.functional.linear", "torch.topk"))


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("None", Declaration("None")),
        ("Unknown", Declaration("Unknown")),
        ("torch.topk", Declaration("Offloaded", ("torch.topk",))),
    ],
)
def test_declaration_accepts_trailing_whitespace(
    entry: str, expected: Declaration
) -> None:
    assert parse_declaration(f"{HEADER}   \n# - {entry}\t \n{END}  \t\n") == expected


def test_discover_adapters_without_importing_them(tmp_path: Path) -> None:
    package = tmp_path / "hf_adapters"
    package.mkdir()
    for name in (
        "hf_new.py",
        "hf_common.py",
        "laya_backend.py",
        "ultralytics_yolo.py",
        "execution.py",
    ):
        (package / name).write_text(
            "raise RuntimeError('do not import')\n", encoding="utf-8"
        )
    assert [path.name for path in discover_adapters(tmp_path)] == [
        "hf_new.py",
        "laya_backend.py",
        "ultralytics_yolo.py",
    ]


def test_wiki_renders_all_statuses_deterministically() -> None:
    declarations = {
        "hf_adapters/hf_sort.py": Declaration("Offloaded", ("torch.sort",)),
        "hf_adapters/hf_clear.py": Declaration("None"),
        "hf_adapters/hf_unclear.py": Declaration("Unknown"),
        "hf_adapters/hf_bad.py": Declaration("Malformed"),
        "hf_adapters/hf_absent.py": Declaration("Missing"),
    }
    markdown = render_page(declarations)
    assert markdown == render_page(dict(reversed(list(declarations.items()))))
    assert "Total adapters: 5" in markdown
    assert "Without CPU offloading: 1 (20.0%)" in markdown
    assert "With CPU offloading: 1" in markdown
    assert "Unknown or invalid: 3 (1 unknown, 1 missing, 1 malformed)" in markdown
    for name, value in (
        ("absent", "Missing"),
        ("bad", "Malformed"),
        ("clear", "None"),
        ("sort", "`torch.sort`"),
        ("unclear", "Unknown"),
    ):
        assert (
            f"| [{name}](https://github.com/torch-spyre/hf-adapters/blob/main/"
            f"hf_adapters/hf_{name}.py) | {value} |"
        ) in markdown


def test_every_adapter_has_a_valid_cpu_offloading_declaration() -> None:
    declarations = collect_declarations(ROOT)
    assert declarations, "No adapters discovered"
    invalid = [
        f"{path}: {declaration.status}: {declaration.error}"
        for path, declaration in declarations.items()
        if declaration.status in {"Missing", "Malformed"}
    ]
    assert not invalid, "Invalid CPU Offloading declarations:\n" + "\n".join(invalid)
