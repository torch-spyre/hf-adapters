"""manage_cache main(): gated and missing repos warn; other errors fail the job."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

CACHE_CONFIG_DIR = Path(__file__).resolve().parent.parent / ".github" / "cache_config"
if str(CACHE_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CACHE_CONFIG_DIR))

import manage_cache  # noqa: E402

DEFAULT_MODELS = [
    "ok/a",
    "google/gemma-3-1b-it",
    "deepseek-ai/dspark_granite_4_1_8b_block7",
]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    errors: dict[str, Exception],
    models: list[str] | None = None,
) -> int:
    monkeypatch.setenv("HF_TOKEN", "t")

    def fake_snapshot(repo_id: str, **_: object) -> None:
        if repo_id in errors:
            raise errors[repo_id]

    with (
        patch.object(
            manage_cache,
            "cache_warmed_model_paths",
            return_value=models or DEFAULT_MODELS,
        ),
        patch.object(manage_cache, "cache_warmed_dataset_files", return_value=[]),
        patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot),
    ):
        try:
            manage_cache.main()
        except SystemExit as e:
            return int(e.code or 0)
    return 0


def _http_err(cls: type, msg: str) -> Exception:
    return cls(msg, response=MagicMock(status_code=403, headers={}))


def test_only_gated_and_missing_is_green(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(
        monkeypatch,
        {
            "google/gemma-3-1b-it": _http_err(GatedRepoError, "gated"),
            "deepseek-ai/dspark_granite_4_1_8b_block7": _http_err(
                RepositoryNotFoundError, "missing"
            ),
        },
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Skipped, gated with no access (1): ['google/gemma-3-1b-it']" in out
    assert (
        "Skipped, missing on the Hub (1): "
        "['deepseek-ai/dspark_granite_4_1_8b_block7']" in out
    )


def test_other_error_still_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(
        monkeypatch,
        {
            "google/gemma-3-1b-it": _http_err(GatedRepoError, "gated"),
            "x/d": RuntimeError("404 xet"),
        },
        models=DEFAULT_MODELS + ["x/d"],
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "Failed artifacts: ['x/d']" in out
    assert "Skipped, gated with no access (1): ['google/gemma-3-1b-it']" in out


def test_non_pytorch_formats_are_ignored() -> None:
    for pattern in ("*.pt", "*.bin", "*.onnx", "*.tflite", "*.msgpack", "*.h5", "*.ot"):
        assert pattern in manage_cache.WEIGHT_IGNORE_PATTERNS


def test_unexpected_gated_or_missing_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(
        monkeypatch,
        {
            "g/b": _http_err(GatedRepoError, "gated"),
            "m/c": _http_err(RepositoryNotFoundError, "missing"),
        },
        models=DEFAULT_MODELS + ["g/b", "m/c"],
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "Failed artifacts: ['g/b', 'm/c']" in out
