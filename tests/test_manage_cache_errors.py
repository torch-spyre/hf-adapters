"""manage_cache main(): gated and missing repos warn; other errors fail the job.

The adapter-coverage lane installs only pytest and PyYAML, matching
manage_cache's lazy huggingface_hub imports. huggingface_hub is therefore
stubbed in sys.modules: main() imports it lazily at call time, so the stub's
snapshot_download and exception classes are the very objects under test.
"""

import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

CACHE_CONFIG_DIR = Path(__file__).resolve().parent.parent / ".github" / "cache_config"
if str(CACHE_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(CACHE_CONFIG_DIR))

import manage_cache  # noqa: E402

DEFAULT_MODELS = [
    "ok/a",
    "google/gemma-3-1b-it",
    "deepseek-ai/dspark_granite_4_1_8b_block7",
]


class HubStub(types.ModuleType):
    """huggingface_hub stand-in for the bare CPU lane."""

    def __init__(self) -> None:
        super().__init__("huggingface_hub")
        errors = types.ModuleType("huggingface_hub.errors")

        class HfHubHTTPError(Exception):
            pass

        class GatedRepoError(HfHubHTTPError):
            pass

        class RepositoryNotFoundError(HfHubHTTPError):
            pass

        self.GatedRepoError = GatedRepoError
        self.RepositoryNotFoundError = RepositoryNotFoundError
        errors.GatedRepoError = GatedRepoError
        errors.RepositoryNotFoundError = RepositoryNotFoundError
        self.errors = errors
        self.snapshot_download = None
        # cache_dataset_files imports this lazily even for an empty file list.
        self.hf_hub_download = None


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> HubStub:
    stub = HubStub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", stub.errors)
    return stub


def _run(
    monkeypatch: pytest.MonkeyPatch,
    hub: HubStub,
    errors: dict[str, Exception],
    models: list[str] | None = None,
) -> int:
    monkeypatch.setenv("HF_TOKEN", "t")

    def fake_snapshot(repo_id: str, **_: object) -> None:
        if repo_id in errors:
            raise errors[repo_id]

    hub.snapshot_download = fake_snapshot
    with (
        patch.object(
            manage_cache,
            "cache_warmed_model_paths",
            return_value=models or DEFAULT_MODELS,
        ),
        patch.object(manage_cache, "cache_warmed_dataset_files", return_value=[]),
    ):
        try:
            manage_cache.main()
        except SystemExit as e:
            return int(e.code or 0)
    return 0


def test_only_gated_and_missing_is_green(
    monkeypatch: pytest.MonkeyPatch,
    hub: HubStub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run(
        monkeypatch,
        hub,
        {
            "google/gemma-3-1b-it": hub.GatedRepoError("gated"),
            "deepseek-ai/dspark_granite_4_1_8b_block7": hub.RepositoryNotFoundError(
                "missing"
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
    monkeypatch: pytest.MonkeyPatch,
    hub: HubStub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run(
        monkeypatch,
        hub,
        {
            "google/gemma-3-1b-it": hub.GatedRepoError("gated"),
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
    monkeypatch: pytest.MonkeyPatch,
    hub: HubStub,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run(
        monkeypatch,
        hub,
        {
            "g/b": hub.GatedRepoError("gated"),
            "m/c": hub.RepositoryNotFoundError("missing"),
        },
        models=DEFAULT_MODELS + ["g/b", "m/c"],
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "Failed artifacts: ['g/b', 'm/c']" in out


def test_stub_mirrors_real_hub_exception_names() -> None:
    """The stub must track the real class names; runs where huggingface_hub exists."""
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import errors

    for name in ("GatedRepoError", "RepositoryNotFoundError"):
        assert hasattr(errors, name), f"huggingface_hub no longer exposes {name}"
        assert hasattr(HubStub(), name)
