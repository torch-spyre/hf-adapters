"""Offline regression tests for discovery throttling; run with --noconftest."""

import json
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from huggingface_hub import HfApi, ModelInfo
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from transformers import BertConfig, LlamaConfig, PretrainedConfig

from hf_adapters import _model_loading
from utils import hf_model_catalog as catalog
from utils.fetch_curated_models_metadata import _create_fetch_metadata
from utils.fetch_top_embedding_models import keep as keep_embedding
from utils.fetch_top_generative_models import _is_encoder_only
from utils.fetch_top_generative_models import keep as keep_generative

_NOW = datetime(2026, 11, 22, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record delays without sleeping and reject any accidental live HTTP call."""
    delays: list[float] = []
    monkeypatch.setattr(catalog.time, "sleep", delays.append)
    monkeypatch.setattr(catalog.time, "time", lambda: _NOW.timestamp())
    monkeypatch.setattr(_model_loading, "cached_file", Mock(return_value=None))

    def no_network(
        self: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP request: {request.url}")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    return delays


def _http_error(
    status: int = 429, headers: dict[str, str] | None = None
) -> HfHubHTTPError:
    response = httpx.Response(
        status,
        headers=headers,
        request=httpx.Request("GET", "https://huggingface.co/api/models"),
    )
    return HfHubHTTPError("Simulated Hub failure", response=response)


def _model() -> ModelInfo:
    return ModelInfo(
        id="org/model",
        config={"model_type": "bert"},
        library_name="sentence-transformers",
        siblings=[{"rfilename": "model.safetensors"}],
    )


def _build_catalog(kind: str) -> list[dict[str, object]]:
    keeper: Callable[[ModelInfo, str | bool], tuple[bool, str]] = (
        keep_generative if kind == "generative" else keep_embedding
    )
    return catalog.build_catalog(
        fetch_fn=lambda limit: [_model()],
        filter_fn=lambda model: keeper(model, False),
        limit=1,
        output_csv=None,
        label=kind,
        token=False,
    )


@pytest.mark.parametrize(
    ("headers", "expected_wait"),
    [
        ({"Retry-After": "134"}, 135.0),
        ({"RateLimit": '"api";r=0;t=134'}, 135.0),
        ({"Retry-After": "2", "RateLimit": '"api";r=0;t=134'}, 135.0),
        ({"Retry-After": "180", "RateLimit": '"api";r=0;t=134'}, 181.0),
        (
            {
                "Retry-After": format_datetime(
                    _NOW + timedelta(seconds=134), usegmt=True
                )
            },
            135.0,
        ),
        ({"Retry-After": "0"}, 1.0),
        ({}, 301.0),
        ({"Retry-After": "invalid", "RateLimit": "invalid"}, 301.0),
        ({"Retry-After": "-1"}, 301.0),
        ({"RateLimit": '"api";r=10;t=134'}, 301.0),
    ],
)
def test_listing_recovers_after_advertised_wait(
    headers: dict[str, str], expected_wait: float, waits: list[float]
) -> None:
    request = Mock(side_effect=[_http_error(headers=headers), ["org/model"]])

    assert catalog.with_transient_retry(request, "listing") == ["org/model"]
    assert request.call_count == 2
    assert waits == [expected_wait]


def test_later_page_failure_restarts_without_duplicates(waits: list[float]) -> None:
    attempts = 0

    def listing() -> Iterator[str]:
        nonlocal attempts
        attempts += 1
        yield "org/first"
        if attempts == 1:
            raise _http_error(headers={"Retry-After": "134"})
        yield "org/second"

    assert catalog.with_transient_retry(listing, "listing") == [
        "org/first",
        "org/second",
    ]
    assert attempts == 2
    assert waits == [135.0]


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_gateway_errors_keep_exponential_backoff(
    status: int, waits: list[float]
) -> None:
    request = Mock(side_effect=[_http_error(status), _http_error(status), ["ok"]])

    assert catalog.with_transient_retry(request, "listing") == ["ok"]
    assert waits == [2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_listing_errors_are_not_retried(
    status: int, waits: list[float]
) -> None:
    error = _http_error(status)
    request = Mock(side_effect=error)

    with pytest.raises(HfHubHTTPError) as caught:
        catalog.with_transient_retry(request, "listing")

    assert caught.value is error
    assert request.call_count == 1
    assert waits == []


@pytest.mark.parametrize("lookup", ["remote_code", "config_type", "encoder_only"])
@pytest.mark.parametrize("wrapping", ["direct", "cause", "context"])
def test_config_lookups_recover_from_wrapped_throttling(
    monkeypatch: pytest.MonkeyPatch,
    lookup: str,
    wrapping: str,
    waits: list[float],
) -> None:
    http_error = _http_error(headers={"RateLimit": '"resolvers";r=0;t=134'})
    error: Exception = http_error
    if wrapping != "direct":
        error = OSError("Unable to load config")
        if wrapping == "cause":
            error.__cause__ = http_error
        else:
            error.__context__ = http_error
    request = Mock(side_effect=[error, BertConfig()])
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)

    if lookup == "remote_code":
        assert catalog.contains_remote_code(_model()) is False
    elif lookup == "encoder_only":
        assert _is_encoder_only(_model(), False) is True
    else:
        assert catalog.get_config_type("org/model", False) == "BertConfig"

    assert request.call_count == 2
    assert waits == [135.0]


@pytest.mark.parametrize("kind", ["generative", "embedding"])
def test_catalog_retries_throttled_subfolder_discovery(
    monkeypatch: pytest.MonkeyPatch, kind: str, waits: list[float]
) -> None:
    config: PretrainedConfig = LlamaConfig() if kind == "generative" else BertConfig()
    monkeypatch.setattr(
        _model_loading.AutoConfig, "from_pretrained", Mock(return_value=config)
    )
    layout_request = Mock(
        side_effect=[_http_error(headers={"Retry-After": "134"}), None, None, None]
    )
    monkeypatch.setattr(_model_loading, "cached_file", layout_request)

    rows: list[dict[str, object]] = _build_catalog(kind)

    assert [row["model_id"] for row in rows] == ["org/model"]
    assert waits == [135.0]
    layout_request.assert_any_call(
        "org/model",
        "modules.json",
        token=False,
        _raise_exceptions_for_missing_entries=False,
    )


@pytest.mark.parametrize("kind", ["generative", "embedding"])
def test_subfolder_retry_exhaustion_aborts_catalog(
    monkeypatch: pytest.MonkeyPatch, kind: str, waits: list[float]
) -> None:
    layout_request = Mock(side_effect=_http_error(503))
    monkeypatch.setattr(_model_loading, "cached_file", layout_request)

    with pytest.raises(catalog.HubRetryExhaustedError, match="503 after 5 attempts"):
        _build_catalog(kind)

    assert layout_request.call_count == 5
    assert waits == [2.0, 4.0, 8.0, 16.0]


@pytest.mark.parametrize("kind", ["generative", "embedding"])
def test_catalog_keeps_model_after_throttled_config_recovers(
    monkeypatch: pytest.MonkeyPatch, kind: str, waits: list[float]
) -> None:
    config: PretrainedConfig = LlamaConfig() if kind == "generative" else BertConfig()
    request = Mock(
        side_effect=[
            _http_error(headers={"Retry-After": "134"}),
            config,
            config,
            config,
        ]
    )
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)

    rows: list[dict[str, object]] = _build_catalog(kind)

    assert [row["model_id"] for row in rows] == ["org/model"]
    assert rows[0]["config_class"] == type(config).__name__
    assert waits == [135.0]


@pytest.mark.parametrize(
    "phase",
    ["listing", "curated", "generative", "embedding", "config_type", "encoder_only"],
)
@pytest.mark.parametrize("status", [429, 503])
def test_exhaustion_fails_visibly_instead_of_dropping_models(
    monkeypatch: pytest.MonkeyPatch, phase: str, status: int, waits: list[float]
) -> None:
    error = _http_error(status, {"Retry-After": "134"})
    request = Mock(side_effect=error)
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)
    api = HfApi(token=False)
    monkeypatch.setattr(api, "model_info", request)

    with pytest.raises(
        catalog.HubRetryExhaustedError, match=f"{status} after 5 attempts"
    ) as caught:
        if phase == "listing":
            catalog.with_transient_retry(request, "listing")
        elif phase == "curated":
            _create_fetch_metadata(["org/model"])(api, 1)
        elif phase == "config_type":
            catalog.get_config_type("org/model", False)
        elif phase == "encoder_only":
            _is_encoder_only(_model(), False)
        else:
            _build_catalog(phase)

    assert caught.value.__cause__ is error
    assert request.call_count == 5
    assert waits == ([135.0] * 4 if status == 429 else [2.0, 4.0, 8.0, 16.0])


def test_curated_metadata_recovers_after_throttling(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    api = HfApi(token=False)
    request = Mock(side_effect=[_http_error(headers={"Retry-After": "134"}), _model()])
    monkeypatch.setattr(api, "model_info", request)

    rows: list[ModelInfo] = _create_fetch_metadata(["org/model"])(api, 1)

    assert [row.id for row in rows] == ["org/model"]
    assert waits == [135.0]


def test_missing_curated_model_still_skips_without_retry(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    api = HfApi(token=False)
    request = Mock(side_effect=[_http_error(404), _model()])
    monkeypatch.setattr(api, "model_info", request)

    rows: list[ModelInfo] = _create_fetch_metadata(["org/missing", "org/model"])(api, 2)

    assert [row.id for row in rows] == ["org/model"]
    assert request.call_count == 2
    assert waits == []


def _wrapped_network_error(
    error: httpx.TransportError | None = None,
) -> OSError:
    """Mirror the chain Transformers raises when the Hub cannot be reached."""
    network_error: httpx.TransportError = error or httpx.ConnectError(
        "Connection reset"
    )
    hub_error = LocalEntryNotFoundError("Cannot find the requested files")
    hub_error.__cause__ = network_error
    wrapped = OSError("We couldn't connect to 'https://huggingface.co'")
    wrapped.__cause__ = hub_error
    return wrapped


def _wrapped_http_error(status: int) -> OSError:
    wrapped = OSError("There was a specific connection error")
    wrapped.__cause__ = _http_error(status)
    return wrapped


_REMOTE_CODE_ERROR = ValueError(
    "The repository org/model contains custom code which must be executed"
)


def test_remote_code_value_error_is_still_rejected(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    request = Mock(side_effect=_REMOTE_CODE_ERROR)
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)

    assert catalog.contains_remote_code(_model()) is True
    assert keep_generative(_model(), False) == (False, "requires trust_remote_code")
    assert keep_embedding(_model(), False) == (False, "requires trust_remote_code")
    assert catalog.get_config_type("org/model", False) is None
    assert request.call_count == 4
    assert waits == []


@pytest.mark.parametrize(
    "error",
    [
        PermissionError("Read-only HF_HOME"),
        OSError("Missing config"),
        _wrapped_http_error(401),
        _wrapped_http_error(403),
        _wrapped_http_error(404),
    ],
    ids=["permission", "missing-config", "http-401", "http-403", "http-404"],
)
def test_non_remote_code_failures_are_not_reclassified(
    monkeypatch: pytest.MonkeyPatch, error: OSError, waits: list[float]
) -> None:
    request = Mock(side_effect=error)
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)
    reason: str = f"exception during contains_remote_code ({type(error).__name__})"

    with pytest.raises(type(error)) as caught:
        catalog.contains_remote_code(_model())
    assert caught.value is error
    assert keep_generative(_model(), False) == (False, reason)
    assert keep_embedding(_model(), False) == (False, reason)
    # A degraded config_class is still the right outcome for the enrichment step.
    assert catalog.get_config_type("org/model", False) is None
    assert request.call_count == 4
    assert waits == []


@pytest.mark.parametrize("lookup", ["remote_code", "config_type", "listing"])
@pytest.mark.parametrize(
    "network_error",
    [
        httpx.ConnectError("Connection reset"),
        httpx.ReadError("Connection reset while reading"),
        httpx.WriteError("Connection reset while writing"),
        httpx.ReadTimeout("Read timed out"),
        httpx.RemoteProtocolError("Server disconnected"),
    ],
    ids=["connect", "read", "write", "timeout", "protocol"],
)
def test_network_errors_are_retried(
    monkeypatch: pytest.MonkeyPatch,
    lookup: str,
    network_error: httpx.TransportError,
    waits: list[float],
) -> None:
    error: Exception = _wrapped_network_error(network_error)
    if lookup == "listing":
        request = Mock(side_effect=[error, ["org/model"]])
        assert catalog.with_transient_retry(request, "listing") == ["org/model"]
    else:
        request = Mock(side_effect=[error, BertConfig()])
        monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)
        if lookup == "remote_code":
            assert catalog.contains_remote_code(_model()) is False
        else:
            assert catalog.get_config_type("org/model", False) == "BertConfig"

    assert request.call_count == 2
    assert waits == [2.0]


@pytest.mark.parametrize("kind", ["generative", "embedding"])
@pytest.mark.parametrize(
    "network_error_type", [httpx.ConnectError, httpx.ReadError, httpx.WriteError]
)
def test_persistent_network_errors_fail_visibly(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    network_error_type: type[httpx.NetworkError],
    waits: list[float],
) -> None:
    error: OSError = _wrapped_network_error(network_error_type("Connection reset"))
    request = Mock(side_effect=error)
    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", request)

    with pytest.raises(
        catalog.HubRetryExhaustedError,
        match=f"{network_error_type.__name__} after 5 attempts",
    ) as caught:
        _build_catalog(kind)

    assert caught.value.__cause__ is error
    assert request.call_count == 5
    assert waits == [2.0, 4.0, 8.0, 16.0]


@pytest.mark.parametrize("phase", ["filter", "enrichment"])
def test_exhaustion_cancels_queued_config_lookups(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    monkeypatch.setattr(catalog, "_MAX_FETCH_ATTEMPTS", 1)
    monkeypatch.setenv("HF_CATALOG_MAX_WORKERS", "1")
    models: list[ModelInfo] = [_model() for _ in range(20)]
    for index, model in enumerate(models):
        model.id = f"org/model-{index}"
    requested: list[str] = []

    def load_config(model_id: str, **kwargs: object) -> BertConfig:
        requested.append(model_id)
        if model_id == "org/model-0":
            raise _http_error()
        # Give the main thread time to observe the failure and cancel the queue.
        Event().wait(0.01)
        return BertConfig()

    monkeypatch.setattr(_model_loading.AutoConfig, "from_pretrained", load_config)

    def keep(model: ModelInfo) -> tuple[bool, str]:
        if phase == "filter":
            return keep_generative(model, False)
        return True, ""

    with pytest.raises(catalog.HubRetryExhaustedError):
        catalog.build_catalog(
            fetch_fn=lambda limit: models,
            filter_fn=keep,
            limit=len(models),
            output_csv=None,
            label="generative",
            token=False,
        )

    assert requested[0] == "org/model-0"
    assert len(requested) < len(models)


def _st_model(with_modules_json: bool = True) -> ModelInfo:
    siblings: list[dict[str, str]] = [{"rfilename": "model.safetensors"}]
    if with_modules_json:
        siblings.append({"rfilename": "modules.json"})
    return ModelInfo(
        id="org/model",
        config={"model_type": "bert"},
        library_name="sentence-transformers",
        siblings=siblings,
    )


def _serve_modules_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module_types: list[str],
    errors: list[Exception] | None = None,
) -> Mock:
    """Serve a ``modules.json`` listing *module_types*, after raising *errors*."""
    path: Path = tmp_path / "modules.json"
    modules: list[dict[str, object]] = [
        {"idx": i, "name": str(i), "path": "", "type": module_type}
        for i, module_type in enumerate(module_types)
    ]
    path.write_text(json.dumps(modules), encoding="utf-8")
    pending: list[Exception] = list(errors or [])

    def serve(*args: object, **kwargs: object) -> str:
        if pending:
            raise pending.pop(0)
        return str(path)

    download = Mock(side_effect=serve)
    monkeypatch.setattr(catalog, "hf_hub_download", download)
    monkeypatch.setattr(
        _model_loading.AutoConfig, "from_pretrained", Mock(return_value=BertConfig())
    )
    return download


@pytest.mark.parametrize(
    "module_type",
    [
        "modeling_st_wemm.WeMMTransformer",  # repository-hosted module
        "pylate.models.Dense",  # module from another installed package
    ],
)
def test_custom_st_module_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, module_type: str
) -> None:
    download = _serve_modules_json(
        monkeypatch,
        tmp_path,
        ["sentence_transformers.models.Transformer", module_type],
    )

    assert catalog.uses_custom_st_modules(_st_model()) is True
    assert keep_embedding(_st_model(), False) == (
        False,
        "requires trust_remote_code (custom sentence-transformers module)",
    )
    download.assert_called_with("org/model", "modules.json", token=False)


def test_stock_st_modules_are_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _serve_modules_json(
        monkeypatch,
        tmp_path,
        [
            "sentence_transformers.models.Transformer",
            "sentence_transformers.models.Pooling",
            "sentence_transformers.models.Normalize",
        ],
    )

    assert catalog.uses_custom_st_modules(_st_model()) is False
    assert keep_embedding(_st_model(), False) == (True, "")


def test_repo_without_modules_json_makes_no_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    download = Mock()
    monkeypatch.setattr(catalog, "hf_hub_download", download)

    assert catalog.uses_custom_st_modules(_st_model(with_modules_json=False)) is False
    download.assert_not_called()


def test_modules_json_download_retries_throttling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, waits: list[float]
) -> None:
    download = _serve_modules_json(
        monkeypatch,
        tmp_path,
        ["modeling_custom.Custom"],
        errors=[_http_error(503)],
    )

    assert catalog.uses_custom_st_modules(_st_model()) is True
    assert download.call_count == 2
    assert len(waits) == 1


def test_modules_json_permanent_error_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _serve_modules_json(
        monkeypatch,
        tmp_path,
        ["sentence_transformers.models.Transformer"],
        errors=[_http_error(404)],
    )

    assert keep_embedding(_st_model(), False) == (
        False,
        "exception during uses_custom_st_modules (HfHubHTTPError)",
    )
