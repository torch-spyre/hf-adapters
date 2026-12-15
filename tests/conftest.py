# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Root conftest — CPU-patch scaffolding and global pytest hooks.

Module-level code below runs at conftest import — i.e. before any test module
in tests/ is loaded — so adapter modules bind to a CPU-patched ``hf_common``.
The trick: load ``hf_common.py`` via importlib, set ``DEVICE = "cpu"``, install
it in ``sys.modules`` under the canonical name, then synthesize an
``hf_adapters`` package pointing at the source directory. Subsequent
``import hf_adapters.X`` calls find our patched version first.

The defensive ``assert`` below fails loudly if anything imported ``hf_adapters``
before pytest reached us — which would lock in the un-patched DEVICE and
silently break CPU tests.
Only the CPU lane (``pytest tests/cpu/...``) opts into the
``DEVICE="cpu"`` patch, detected via ``sys.argv``. Ambiguous invocations fall
through to the real ``DEVICE="spyre"``, which fails loudly off-pod rather than
silently running a Spyre probe on CPU.

``model_registry`` populates ``CAUSAL_KEYS`` / ``EMBED_KEYS`` itself at import
time off ``hf_adapters.auto_spyre_model.CONFIG_TO_ADAPTER_MODULE_MAPPING``. In
the CPU lane, the patched ``auto_spyre_model`` must already be in
``sys.modules`` before ``model_registry`` is imported — the block below
arranges that ordering.

CPU-lane test helpers and fixtures live in ``tests/cpu/conftest.py``.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
import types
import warnings
from typing import TYPE_CHECKING, Any, Union

import pytest
import torch
from _pytest.config import Config
from _pytest.config.argparsing import Parser
from _pytest.mark.structures import Mark
from _pytest.nodes import Item
from _pytest.python import Metafunc
from transformers import AutoModelForCausalLM, PretrainedConfig

if TYPE_CHECKING:
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    from hf_adapters import hf_qwen4_moe

# NOTE: do NOT import hf_adapters at module top level. The CPU patch block below
# rebuilds ``hf_adapters.hf_common`` with ``DEVICE='cpu'`` and asserts that no
# import has materialized it yet; a top-level import here would always trip that
# assert. Dtype policy and model-load helpers are imported lazily below.
# CONFIG_TO_ADAPTER_MODULE_MAPPING / resolve_adapter_module are imported lazily
# below (after the CPU patch) so the editable-install .pth cannot pre-load
# hf_common before the patch runs.

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTERS_DIR = os.path.join(REPO_ROOT, "hf_adapters")

# ---------------------------------------------------------------------------

# Make tests/ importable so model_registry and helpers resolve from any subdir.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

# Spyre is the default target: the unpatched hf_adapters ships DEVICE="spyre",
# so a spyre run needs no setup. Only the CPU lane (`pytest tests/cpu/...`)
# requires the destructive DEVICE="cpu" patch below, and it must opt in by
# having `tests/cpu` in an argv entry. Anything ambiguous (a bare
# `python probe.py` importing tests/, `pytest -k ...` from the tests/ root)
# falls through to the real DEVICE="spyre" — which fails LOUDLY off-pod rather
# than silently masquerading a spyre probe on CPU.
_TARGETS_CPU = any(
    "tests/cpu" in a or a.rstrip("/").endswith("tests/cpu") for a in sys.argv
)

# This module body may execute more than once: pytest first imports it as the
# rootdir conftest (bare name ``conftest``), and a test doing
# ``from tests.conftest import ...`` triggers a second import under the dotted
# package name. The second run must be a no-op for the patch block — the CPU
# patch is already installed — so guard on whether our patched hf_common is
# already present. A bare assert here would misfire on that benign re-import.
_ALREADY_PATCHED = (
    getattr(sys.modules.get("hf_adapters.hf_common"), "DEVICE", None) == "cpu"
)

if _TARGETS_CPU and not _ALREADY_PATCHED:
    assert "hf_adapters.hf_common" not in sys.modules, (
        "hf_adapters.hf_common was imported before tests/conftest.py ran; "
        "the DEVICE='cpu' patch will not apply. Check for plugins or other "
        "conftests that import hf_adapters at collection time."
    )

    _common_path = os.path.join(ADAPTERS_DIR, "hf_common.py")
    _common_spec = importlib.util.spec_from_file_location(
        "hf_adapters.hf_common", _common_path
    )
    _common_mod = importlib.util.module_from_spec(_common_spec)
    sys.modules["hf_adapters.hf_common"] = _common_mod
    _common_spec.loader.exec_module(_common_mod)
    _common_mod.DEVICE = "cpu"

    _pkg = types.ModuleType("hf_adapters")
    _pkg.__path__ = [ADAPTERS_DIR]
    sys.modules["hf_adapters"] = _pkg
    setattr(_pkg, "hf_common", _common_mod)

    # Pre-load auto_spyre_model with the patched hf_common already in sys.modules
    # so model_registry's top-level import reuses the patched modules.
    _auto_path = os.path.join(ADAPTERS_DIR, "auto_spyre_model.py")
    _auto_spec = importlib.util.spec_from_file_location(
        "hf_adapters.auto_spyre_model", _auto_path
    )
    _auto_mod = importlib.util.module_from_spec(_auto_spec)
    sys.modules["hf_adapters.auto_spyre_model"] = _auto_mod
    _auto_spec.loader.exec_module(_auto_mod)
    setattr(_pkg, "auto_spyre_model", _auto_mod)

    # model_registry's top-level import will reuse the patched modules.
    import model_registry  # noqa: E402, F401

elif not _ALREADY_PATCHED:
    # Default (spyre) lane: hf_adapters is imported normally (real
    # DEVICE="spyre"). model_registry populates CAUSAL_PATHS / EMBED_PATHS at
    # import time.
    pass

# When _ALREADY_PATCHED (benign re-import via ``from tests.conftest import ...``)
# both branches are skipped: hf_adapters is patched and the registry is
# already populated from the first execution.

# Lazy import: hf_common is now patched (CPU lane) or the real spyre version
# (spyre lane). Either way hf_adapters is safe to import at this point.
from hf_adapters.auto_spyre_model import (  # noqa: E402
    CONFIG_TO_ADAPTER_MODULE_MAPPING,
    resolve_adapter_module,
)


def encode_generation_inputs(tokenizer: Any, prompts: list[str]):
    """Tokenize canonically, using right padding to exercise input normalization."""
    from hf_adapters.hf_common import encode_prompts

    return encode_prompts(
        tokenizer,
        prompts,
        padding_side="right",
        chat_template_kwargs={"enable_thinking": False},
    )


def pytest_configure(config: Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_spyre: mark test as requiring the Spyre backend device",
    )
    config.addinivalue_line(
        "markers",
        "model_harness(name): identify which model registry harness a test uses",
    )


def pytest_addoption(parser: Parser) -> None:
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run tests marked @pytest.mark.slow (deselected by default)",
    )
    parser.addoption(
        "--model-path",
        action="append",
        default=[],
        help=(
            "Override the ``model_path`` parametrization for every test that "
            "takes it. Repeat the flag to run against multiple models, e.g. "
            "``--model-path foo/bar --model-path baz/qux``. When set, the "
            "registry-derived CAUSAL / EMBED / MASKED_LM / VISION path lists "
            "in the test decorators are ignored."
        ),
    )
    parser.addoption(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help=(
            "Force trust_remote_code=True for every test that loads a model. "
            "Use with --model-path to run a remote-code checkpoint that is not "
            "listed in tests/model_registry.py's REMOTE_CODE_PATHS."
        ),
    )
    parser.addoption(
        "--suite",
        default="",
        help=(
            "Suite key this run belongs to (e.g. ``smoke``, ``token_compare``), used "
            "only to stamp the JUnit ``testtype__<tier>`` tags the CI/CD warehouse "
            "reads. Each Makefile suite target passes its own key; see "
            "tests/_tier_tags.py for the suite -> tier table. Unset means no tier "
            "tag, which costs reuse data but never fails a run."
        ),
    )


@pytest.fixture
def trust_remote_code(request) -> bool | None:
    """CLI override for trust_remote_code.

    ``None`` when the flag is absent — every test then falls back to its
    ``model_path in REMOTE_CODE_PATHS`` check, so registry-driven runs are
    unchanged. ``True`` when ``--trust-remote-code`` is passed, which wins over
    the registry (the escape hatch for off-registry ``--model-path`` runs).
    """
    return True if request.config.getoption("--trust-remote-code") else None


@pytest.fixture(autouse=True)
def _emit_result_tags(request, record_property):
    """Stamp each test's ``testtype__<tier>`` / ``model__<id>`` JUnit tags.

    The CI/CD warehouse reads these to decide whether a tier's coverage already exists
    for an artifact, so a run must record every tier its suite BELONGS to (from
    ``--suite`` via tests/_tier_tags.py), not the one that invoked it. Autouse because
    the tags describe every case, not an opt-in subset.

    Imported inside the fixture and wrapped: tagging is REPORTING, so it must never be
    able to fail a test run. At conftest module scope a bad import aborts collection for
    the whole suite, and pytest then reports the first failing import in the chain --
    which can look like an unrelated dependency error rather than this one.
    """
    suite = request.config.getoption("--suite")
    if not suite:
        return
    try:
        from tests._tier_tags import result_tags
    except Exception as exc:  # pragma: no cover - defensive
        warnings.warn(
            f"result tags unavailable, tests run untagged: {exc!r}", stacklevel=1
        )
        return
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    try:
        for name, value in result_tags(suite, params):
            record_property(name, value)
    except Exception as exc:  # pragma: no cover - defensive
        warnings.warn(f"could not stamp result tags: {exc!r}", stacklevel=1)


def pytest_generate_tests(metafunc: Metafunc) -> None:
    """Rewrite ``model_path`` parametrization when ``--model-path`` is given.

    Every spyre / cpu test that runs over the registry declares
    ``@pytest.mark.parametrize("model_path", CAUSAL_PATHS | EMBED_PATHS | ...)``.
    When the user passes ``--model-path`` on the command line, strip the
    decorator's parametrize markers for ``model_path`` and reparametrize with
    the user-supplied list so any HF model path can be exercised — including
    ones that are not in ``tests/model_registry.py``.
    """
    raw_overrides: list[str] = metafunc.config.getoption("--model-path") or []
    if not raw_overrides:
        return
    if "model_path" not in metafunc.fixturenames:
        return

    # Drop the decorator's own parametrize markers for ``model_path`` so pytest
    # doesn't raise "duplicate parametrization" when we call metafunc.parametrize
    # below. Independent scenario parametrizations are preserved.
    kept: list[Mark] = []
    for marker in metafunc.definition.iter_markers("parametrize"):
        argnames = marker.args[0] if marker.args else ""
        names = [n.strip() for n in argnames.replace(",", " ").split()]
        if "model_path" in names:
            continue
        kept.append(marker)
    metafunc.definition.own_markers = [
        m for m in metafunc.definition.own_markers if m.name != "parametrize"
    ] + kept

    # Re-apply non-blocking xfail(strict=False) only from this test's explicit
    # harness table. A path may be shared by different harnesses with different
    # expected outcomes, so these tables must never be merged.
    import model_registry

    overrides = model_registry._exclude(raw_overrides)
    if not overrides:
        # All requested paths are excluded on this architecture. Rather than raising
        # pytest's empty parameter set error, parametrize with skipped items explaining why.
        params = [
            pytest.param(
                path,
                marks=pytest.mark.skip(
                    reason=f"Model path '{path}' is excluded on {platform.machine()} (see tests/model_lists/exclude.yaml)"
                ),
            )
            for path in raw_overrides
        ]
        metafunc.parametrize("model_path", params, ids=raw_overrides)
        return

    harness_marker = metafunc.definition.get_closest_marker("model_harness")
    harness = harness_marker.args[0] if harness_marker else None
    non_blocking_tables = {
        "causal": model_registry.NON_BLOCKING_CAUSAL_MODELS,
        "vision": model_registry.NON_BLOCKING_VISION_MODELS,
        "embedding": {},
        "multimodal_embedding": {},
        "masked_lm": {},
        "question_answering": {},
        "reranker": {},
        "seq_classification": model_registry.NON_BLOCKING_SEQUENCE_CLASSIFICATION_MODELS,
        "token_classification": {},
        "ctc": {},
        "transducer": {},
        "structured_decision": {},
        "decision": {},
    }
    try:
        non_blocking = non_blocking_tables[harness]
    except (KeyError, TypeError):
        raise pytest.UsageError(f"unknown model harness: {harness!r}") from None

    params = [
        (
            pytest.param(
                path, marks=pytest.mark.xfail(reason=non_blocking[path], strict=False)
            )
            if path in non_blocking
            else path
        )
        for path in overrides
    ]
    metafunc.parametrize("model_path", params, ids=overrides)


def pytest_collection_modifyitems(config: Config, items: list[Item]) -> None:
    """Skip spyre tests if torch_spyre is not installed / device unavailable; skip slow tests unless --run-slow."""
    skip_reason = None
    try:
        import torch
        import torch_spyre  # noqa: F401 — side effect: registers "spyre" device
    except ImportError as e:
        skip_reason = (
            f"import torch_spyre failed under {sys.executable}: {e!r}. "
            "Install it with `uv sync --group spyre`, and if you use a "
            "separately-activated venv, check it's the one uv actually runs "
            "(uv ignores an active VIRTUAL_ENV that doesn't match the project "
            "environment)."
        )
    else:
        try:
            # Verify the device actually registered
            _ = torch.device("spyre")
        except RuntimeError as e:
            skip_reason = (
                f"torch_spyre imported but the 'spyre' device failed to register: {e!r}"
            )

    if skip_reason:
        skip_spyre = pytest.mark.skip(reason=skip_reason)
        for item in items:
            if "tests/spyre/" in item.nodeid or item.get_closest_marker(
                "requires_spyre"
            ):
                item.add_marker(skip_spyre)

    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="slow test; pass --run-slow to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


def _xfail_failure_message(report: pytest.TestReport) -> str:
    """One-line summary of the exception behind an xfail, for CI visibility."""
    longrepr = report.longrepr
    reprcrash = getattr(longrepr, "reprcrash", None)
    message = reprcrash.message if reprcrash is not None else str(longrepr)
    message = " ".join(message.split())
    return message[:300] + "..." if len(message) > 300 else message


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Print the underlying exception for xfail results — pytest's own summary only shows the marker's static `reason=`, hiding the actual error."""
    if (
        report.when == "call"
        and report.skipped
        and getattr(report, "wasxfail", None) is not None
    ):
        os.write(1, f"  [XFAIL ERROR = {_xfail_failure_message(report)}]\n".encode())


def load_ref_model(
    model_path: str,
    adapter_mod: types.ModuleType | None = None,
    auto_model_cls: type = AutoModelForCausalLM,
    trust_remote_code: bool | None = None,
):
    from model_registry import REMOTE_CODE_PATHS

    from hf_adapters.auto_spyre_model import dtype_for_model_path
    from hf_adapters.hf_common import load_model_common

    if trust_remote_code is None:
        trust_remote_code = model_path in REMOTE_CODE_PATHS
    dtype = dtype_for_model_path(
        model_path, target_device="cpu", trust_remote_code=trust_remote_code
    )

    ref_model = load_model_common(
        model_path=model_path,
        module=adapter_mod,
        dtype=dtype,
        auto_model_cls=auto_model_cls,
        trust_remote_code=trust_remote_code,
    )
    return ref_model


def resolve_adapter_module_for_test(
    model_name_or_path: Union[str, os.PathLike[str]],
    mapping: dict[
        type[PretrainedConfig], types.ModuleType
    ] = CONFIG_TO_ADAPTER_MODULE_MAPPING,
    trust_remote_code: bool | None = None,
) -> types.ModuleType:
    from model_registry import REMOTE_CODE_PATHS

    if trust_remote_code is None:
        trust_remote_code = str(model_name_or_path) in REMOTE_CODE_PATHS
    return resolve_adapter_module(
        model_name_or_path=model_name_or_path,
        mapping=mapping,
        trust_remote_code=trust_remote_code,
    )


def qwen3_5_model(
    moe: bool, dtype: torch.dtype = torch.float32, *, key_heads: int = 1
) -> Any:
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

    torch.random.default_generator.manual_seed(351)
    config_type: Any = Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig
    config: Any = config_type(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        eos_token_id=2,
        pad_token_id=0,
    )
    model: Any = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or name.endswith(("A_log", "dt_bias")):
                parameter.add_(0.05 * torch.randn_like(parameter))
    rotary: Any = model.model.rotary_emb
    frequencies: dict[str, torch.Tensor] = {
        name: getattr(rotary, name).clone()
        for name in ("inv_freq", "original_inv_freq")
    }
    model.to(dtype=dtype)
    for name, frequency in frequencies.items():
        setattr(rotary, name, frequency)
    return model


def run_qwen3_5_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    from hf_adapters import hf_common, hf_qwen3_5

    assert sum(chunks) == input_ids.shape[1]
    dtype: torch.dtype = next(model.parameters()).dtype
    capacity: int = hf_common.generation_cache_len(input_ids.shape[1], 1)
    prefill_capacity: int = hf_common._sdpa_compatible_kv_length(
        max(hf_common.BLOCK_SIZE, sum(size for size in chunks if size > 1))
    )
    keys, values = hf_qwen3_5._allocate_caches(
        model, input_ids.shape[0], capacity, dtype, device
    )
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    outputs: list[torch.Tensor] = []
    start: int = 0
    for size in chunks:
        query_positions: torch.Tensor = torch.arange(start, start + size)
        extent: int = prefill_capacity if size > 1 else capacity
        key_positions: torch.Tensor = torch.arange(extent)
        valid_keys: torch.Tensor = torch.nn.functional.pad(
            validity[:, :extent], (0, max(0, extent - validity.shape[1])), value=False
        )
        allowed: torch.Tensor = (
            (key_positions[None, :] <= query_positions[:, None])[None]
            & valid_keys[:, None, :]
            & validity[:, start : start + size, None]
        )
        mask: torch.Tensor = torch.where(
            allowed[:, None], 0.0, torch.finfo(torch.float16).min / 2
        ).to(dtype)
        output: torch.Tensor = hf_qwen3_5._run_forward(
            model,
            input_ids[:, start : start + size].to(device),
            positions[:, start : start + size].to(device),
            mask.to(device),
            hf_common._prefill_cache_inputs(keys, prefill_capacity, size > 1),
            hf_common._prefill_cache_inputs(values, prefill_capacity, size > 1),
            query_positions.to(device),
        )
        outputs.append(output.cpu())
        start += size
    return torch.cat(outputs, dim=1)[..., : model.config.vocab_size], keys, values


def qwen4_config() -> Qwen4MoeTextConfig:
    from transformers import Qwen4MoeTextConfig

    return Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=3,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[1],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        eos_token_id=2,
        pad_token_id=0,
    )


def qwen4_model(
    dtype: torch.dtype = torch.float32, *, indexer_budget: int | None = None
) -> Qwen4MoeForCausalLM:
    from transformers import Qwen4MoeForCausalLM

    # These are CPU reference weights. Global seeding initializes Spyre too,
    # making CPU torchrun workers contend for the pod's devices.
    torch.random.default_generator.manual_seed(867)
    config: Qwen4MoeTextConfig = qwen4_config()
    if indexer_budget is not None:
        config.indexer_budget = indexer_budget
    config._attn_implementation = "sdpa"
    model: Qwen4MoeForCausalLM = Qwen4MoeForCausalLM(config)
    model.eval()
    rotary: Any = model.model.rotary_emb
    frequencies: dict[str, torch.Tensor] = {
        name: getattr(rotary, name).clone()
        for name in ("inv_freq", "original_inv_freq")
    }
    torch.nn.Module.to(model, dtype=dtype)
    # Match from_pretrained: rotary buffers retain FP32 even with FP16/BF16 weights.
    for name, frequency in frequencies.items():
        setattr(rotary, name, frequency)
    with torch.no_grad():
        # Nonzero learned norm offsets exercise grouping and cast boundaries.
        for name, parameter in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.add_(0.05 * torch.randn_like(parameter))
    model.requires_grad_(False)
    return model


def run_qwen4_chunks(
    model: Any,
    input_ids: torch.Tensor,
    validity: torch.Tensor,
    chunks: list[int],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, list[hf_qwen4_moe.CacheEntry], list[hf_qwen4_moe.CacheEntry]]:
    from hf_adapters import hf_common, hf_qwen4_moe

    assert sum(chunks) == input_ids.shape[1]
    dtype: torch.dtype = next(model.parameters()).dtype
    capacity: int = hf_common.generation_cache_len(input_ids.shape[1], 1)
    prefill_capacity: int = hf_common._sdpa_compatible_kv_length(
        max(hf_common.BLOCK_SIZE, sum(size for size in chunks if size > 1))
    )
    keys, values = hf_qwen4_moe._allocate_caches(
        model, input_ids.shape[0], capacity, dtype, device
    )
    positions: torch.Tensor = (validity.long().cumsum(1) - 1).clamp_min(0)
    outputs: list[torch.Tensor] = []
    start: int = 0
    for size in chunks:
        query_positions: torch.Tensor = torch.arange(start, start + size)
        effective_capacity: int = prefill_capacity if size > 1 else capacity
        key_positions: torch.Tensor = torch.arange(effective_capacity)
        active_keys: torch.Tensor = torch.nn.functional.pad(
            validity[:, :effective_capacity],
            (0, max(0, effective_capacity - validity.shape[1])),
            value=False,
        )
        allowed: torch.Tensor = (
            (key_positions[None, :] <= query_positions[:, None])[None, :, :]
            & active_keys[:, None, :]
            & validity[:, start : start + size, None]
        )
        mask: torch.Tensor = torch.where(
            allowed[:, None], 0.0, torch.finfo(torch.float16).min / 2
        ).to(dtype)
        output: torch.Tensor = hf_qwen4_moe._run_forward(
            model,
            input_ids[:, start : start + size].to(device),
            positions[:, start : start + size].to(device),
            mask.to(device),
            (
                hf_common._prefill_cache_inputs(keys, prefill_capacity, True)
                if size > 1
                else keys
            ),
            (
                hf_common._prefill_cache_inputs(values, prefill_capacity, True)
                if size > 1
                else values
            ),
            query_positions.to(device),
        )
        outputs.append(output.to("cpu"))
        start += size
    return torch.cat(outputs, dim=1)[..., : model.config.vocab_size], keys, values
