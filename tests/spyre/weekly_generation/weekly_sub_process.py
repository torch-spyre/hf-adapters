"""The child-process half of the weekly scan: evaluate models, report rows.

Everything here runs in a ``multiprocessing`` "spawn" child started by
``weekly_test.main``, one child per batch. Two consequences shape the module:

* **Torch stays out of module scope.** The heavy imports (``hf_adapters``, the
  Spyre test entry points, ``tests.conftest``) happen inside the functions that
  need them, so the parent — which imports this module only to name
  ``_process_batch`` as the process target — never pays for them.
* **A failure is a row, not an exception.** One bad model must not cost the
  other N-1 in its batch, so every model is evaluated inside its own
  ``try``/``except`` and errors are recorded in the returned dict's
  ``failure_category``/``error`` fields. The one exception is
  ``hardware_exception``, which ends the batch early because the accelerator
  itself is gone.

The child never touches the sink. It returns plain dicts over the queue and the
parent does all the writing, which keeps database credentials and connection
state in one process.
"""

import os
import sys
import traceback as _traceback
import types
from collections.abc import Callable
from datetime import date
from multiprocessing.queues import SimpleQueue
from typing import Any

from huggingface_hub.errors import HfHubHTTPError

from tests.spyre.weekly_generation.failure_categories import (
    FAILURE_CATEGORY_CPU_GENERATE_FAILED,
    FAILURE_CATEGORY_CPU_LOAD_FAILED,
    FAILURE_CATEGORY_HARDWARE_EXCEPTION,
    FAILURE_CATEGORY_MISFORMED_HF_FAILED,
    FAILURE_CATEGORY_MODEL_TOO_LARGE,
    FAILURE_CATEGORY_MOE,
    FAILURE_CATEGORY_NOT_IMPLEMENTED_ADAPTER,
    FAILURE_CATEGORY_QUANTIZED_MODEL,
    FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION,
    FAILURE_CATEGORY_UNSUPPORTED_CHECKPOINT,
    FAILURE_CATEGORY_VERIFICATION_FAILED,
)
from tests.spyre.weekly_generation.model_type import ModelType
from utils.utilities import ts


def _process_batch(
    batch: list[dict[str, Any]],
    adapter_dates: dict[str, str | None],
    result_queue: SimpleQueue,
    model_type: ModelType,
    snapshot_date: date,
) -> None:
    """Worker target: evaluate up to one batch of models in a single spawned child.

    Amortizes the per-child fixed cost (spawn + module imports + kernel
    teardown on exit) across the batch; ``weekly_test``'s
    ``{GENERATIVE,EMBEDDING}_NUMBER_OF_MODEL_PER_PROCESS`` set how many. Puts a
    ``list[dict]`` on the queue — one full result dict per row, in the same order
    as *batch*. If a single model errors, its ``error`` field is populated and
    the loop continues to the next model; the child does NOT abort.

    The queue is the ``multiprocessing.SimpleQueue`` the parent created via its
    spawn context, not an ``asyncio`` one — nothing here is coroutine-based.

    Exits via ``os._exit(0)`` rather than returning; see the comment at the end
    for why skipping interpreter shutdown is what actually frees the card.

    Each returned dict has the same shape ``main`` expects for a rec plus an
    ``error`` field (str or None):

        {
            "model_name":       ...,
            "config_class":     ...,
            "adapter_name":     ...,
            "added_date":       ...,   # ISO 8601 str or None
            "snapshot_date":    ...,   # date object
            "verified_on_cpu":  bool,
            "verified_on_gpu":  False,
            "verified_on_spyre": bool,
            "curated":          bool,
            "num_downloads":    int,
            "family":           str,
            "architecture":     str,
            "parameters_number": int,
            "error":            None or str,
            "failure_category": None or str,
        }
    """
    import time as _t

    _child_entered: float = _t.monotonic()
    print(
        f"{ts()}       child[{os.getpid()}] entered _process_batch with {len(batch)} model(s)",
        flush=True,
    )

    from hf_adapters.auto_spyre_model import (
        CONFIG_TO_ADAPTER_MODULE_MAPPING,
        IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
    )
    from tests.conftest import resolve_adapter_module_for_test

    results: list[dict[str, Any]] = []
    for row in batch:
        model_path: str = str(row["model_id"])
        rec: dict[str, Any] = {
            "model_name": model_path,
            "config_class": row.get("config_class"),
            "adapter_name": "",
            "added_date": None,
            "snapshot_date": snapshot_date,
            "verified_on_cpu": False,
            "verified_on_gpu": False,
            "verified_on_spyre": False,
            "fully_on_spyre": None,
            "cpu_ops": (),
            "curated": bool(row["curated"]),
            "num_downloads": int(row.get("downloads") or 0),
            "family": str(row.get("model_type") or ""),
            "architecture": str(row.get("architectures") or ""),
            "parameters_number": int(row.get("parameters") or 0),
            "error": None,
            "failure_category": None,
        }
        print(f"{ts()} - {model_path} " + ("\t(curated)" if row["curated"] else ""))
        try:
            try:
                adapter_module = (
                    resolve_adapter_module_for_test(
                        model_path,
                        mapping=IMAGE_TEXT_TO_TEXT_CONFIG_TO_ADAPTER_MODULE_MAPPING,
                    )
                    if model_type == ModelType.VISION
                    else resolve_adapter_module_for_test(
                        model_path, mapping=CONFIG_TO_ADAPTER_MODULE_MAPPING
                    )
                )
            except Exception as _adapter_exc:
                from hf_adapters.hf_common import SpyreUnsupportedModelError

                if row.get("is_moe"):
                    rec["failure_category"] = FAILURE_CATEGORY_MOE
                elif isinstance(_adapter_exc, SpyreUnsupportedModelError):
                    rec["failure_category"] = FAILURE_CATEGORY_UNSUPPORTED_CHECKPOINT
                else:
                    rec["failure_category"] = FAILURE_CATEGORY_NOT_IMPLEMENTED_ADAPTER
                raise
            adapter_name: str = os.path.splitext(
                os.path.basename(adapter_module.__file__)
            )[0]
            rec["adapter_name"] = adapter_name
            rec["added_date"] = adapter_dates.get(adapter_name)

            metrics = eval_model(model_path, adapter_module, model_type)
            rec["verified_on_cpu"] = bool(metrics.get("load", False))
            rec["verified_on_spyre"] = bool(metrics.get("correct", False))
            rec["fully_on_spyre"] = metrics.get("fully_on_spyre")
            rec["cpu_ops"] = metrics.get("cpu_ops", ())
            rec["error"] = metrics.get("error") or None
            rec["failure_category"] = metrics.get("failure_category") or None
            if not rec["verified_on_cpu"] and rec["failure_category"] is None:
                rec["failure_category"] = _classify_failure(
                    rec["error"] or "", FAILURE_CATEGORY_CPU_LOAD_FAILED
                )
        except Exception as e:
            # Skip the error/traceback for shallow failure categories where the
            # failure_category itself is fully self-describing.
            if rec["failure_category"] not in (
                FAILURE_CATEGORY_MOE,
                FAILURE_CATEGORY_NOT_IMPLEMENTED_ADAPTER,
                FAILURE_CATEGORY_UNSUPPORTED_CHECKPOINT,
                FAILURE_CATEGORY_MODEL_TOO_LARGE,
            ):
                rec["error"] = (
                    f"{type(e).__name__}: {e}\n"
                    f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
                )
            if rec["failure_category"] is None:
                rec["failure_category"] = FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION
        results.append(rec)
        print(
            f"{ts()}       child[{os.getpid()}] finished model "
            f"{len(results)}/{len(batch)}: {model_path!r}  "
            f"(verified_on_cpu={rec['verified_on_cpu']}, "
            f"verified_on_spyre={rec['verified_on_spyre']}, "
            f"fully_on_spyre={rec['fully_on_spyre']}, "
            f"cpu_ops={rec['cpu_ops']}, "
            f"failure_category={rec['failure_category']}, "
            f"error={rec['error']})",
            flush=True,
        )
        # Bail out of the batch immediately on a hardware exception — the
        # Spyre device is unreachable, so every remaining model in this
        # batch would hit the same wall. The parent picks up the signal
        # from the returned results and aborts the outer loop.
        if rec["failure_category"] == FAILURE_CATEGORY_HARDWARE_EXCEPTION:
            print(
                f"{ts()}       child[{os.getpid()}] aborting batch — "
                f"hardware_exception detected; "
                f"{len(batch) - len(results)} model(s) not attempted",
                flush=True,
            )
            break

    result_queue.put(results)
    print(
        f"{ts()}       child[{os.getpid()}] done in "
        f"{_t.monotonic() - _child_entered:.2f}s ({len(results)} results)",
        flush=True,
    )

    # Skip Python's graceful shutdown: no atexit handlers, no thread
    # finalization, no torch/torch_spyre destructors walking the tensor graph
    # that the kernel is about to reclaim in bulk anyway. Closing the Spyre
    # device FD on _exit(2) triggers the driver's own release path (VFIO
    # unmap-all + IOMMU teardown), which is what actually returns the
    # accelerator memory. Prior measurements: leaving Python's graceful
    # shutdown in place cost ~30 s per child; running gc.collect() here on
    # top of that added another ~20 s.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _classify_failure(err: str, default: str) -> str:
    """Bucket a raw error/traceback string into a failure_category.

    Signals in order of specificity:

    * ``"Failed to open the IBM Spyre VFIO device"`` — the accelerator itself
      is unreachable (driver, permissions, another process holding it, …);
      the model under test is not to blame, so tag as hardware_exception.
    * ``"quantiz"`` / ``"optimum"`` — bitsandbytes / AWQ / GPTQ error text
      almost always contains ``quantiz``, and ``optimum`` catches the
      optimum-quanto / optimum-neuron loaders.

    Anything unrecognised falls through to *default* (usually the surrounding
    context's fallback: cpu_load_failed at load time, test_execution_exception
    at eval time).
    """
    if not err:
        return default
    if "Failed to open the IBM Spyre VFIO device" in err or "Replace card" in err:
        return FAILURE_CATEGORY_HARDWARE_EXCEPTION
    if "does not appear to have files named ('model" in err:
        return FAILURE_CATEGORY_MISFORMED_HF_FAILED
    lowered: str = err.lower()
    if "quantiz" in lowered or "optimum" in lowered:
        return FAILURE_CATEGORY_QUANTIZED_MODEL
    return default


def eval_model(
    model_id: str, adapter: types.ModuleType | None, model_type: ModelType
) -> dict[str, Any]:
    """Load *model_id* on CPU then run the mode's verification pipeline.

    Generative mode: CPU-load → CPU-generate (single-prompt HF forward pass)
    → Spyre smoke + token-compare. The intermediate CPU-generate step catches
    lazy shape errors, tokenizer/config mismatches, and custom-code bugs that
    don't surface at ``from_pretrained`` time; on failure the row is tagged
    ``cpu_generate_failed`` and the Spyre steps are skipped.

    Embedding mode: CPU-load → Spyre cosine-compare (no generate step —
    embedders don't have a ``.generate()`` method).

    Vision mode: CPU-load → ``vlm_compare_spyre`` (stock image+text greedy on CPU,
    then the adapter on Spyre teacher-forced on stock's tokens; fails on a per-step
    logit cosine below its floor or an empty free-run caption). No separate
    CPU-generate step: the stock CPU reference inside the compare is one.

    Returns a metrics dict with keys ``load``, ``correct``, ``error``,
    ``failure_category``, ``fully_on_spyre`` and ``cpu_ops``. ``correct`` is ``smoke_passed and not mismatches``
    — in embedding and vision modes there is no smoke step, so ``smoke_passed``
    is treated as True and the outcome reduces to ``not mismatches``.
    """
    load_on_cpu = False
    mismatches = True
    result: dict[str, Any] = {
        "error": "",
        "failure_category": None,
        "fully_on_spyre": None,
        "cpu_ops": (),
    }

    try:
        if adapter is not None:
            load_on_cpu, load_error = _load_on_cpu(
                model_path=model_id, model_type=model_type, adapter=adapter
            )
            if load_error and not result["error"]:
                result["error"] = load_error
            if load_on_cpu:
                if model_type == ModelType.GENERATIVE:
                    # Extra CPU-generate step — a load that succeeds but crashes
                    # here means the checkpoint is malformed in a way that only
                    # surfaces during forward. Stop before we waste Spyre time.
                    generate_ok, generate_error = _cpu_generate(model_path=model_id)
                    if not generate_ok:
                        if generate_error and not result["error"]:
                            result["error"] = generate_error
                        result["failure_category"] = _classify_failure(
                            generate_error or "",
                            FAILURE_CATEGORY_CPU_GENERATE_FAILED,
                        )
                    else:
                        from tests.spyre.test_e2e_token_compare_spyre import (
                            token_compare_spyre,
                        )

                        mismatches, _ = _compare_with_execution(
                            token_compare_spyre, model_id, result
                        )
                elif model_type == ModelType.VISION:
                    from tests.spyre.test_vlm_e2e_spyre import (
                        VLMCpuReferenceError,
                        vlm_compare_spyre,
                    )

                    try:
                        mismatches, _ = _compare_with_execution(
                            vlm_compare_spyre, model_id, result
                        )
                    except VLMCpuReferenceError as e:
                        # The stock CPU reference failed before Spyre ran: record it
                        # like the generative lane's CPU-generate step.
                        cause: BaseException = e.__cause__ or e
                        cpu_err: str = f"{e}\n" + "".join(
                            _traceback.format_exception(cause)[-6:]
                        )
                        result["error"] = cpu_err
                        result["failure_category"] = _classify_failure(
                            cpu_err, FAILURE_CATEGORY_CPU_GENERATE_FAILED
                        )
                else:
                    from tests.spyre.test_e2e_embed_compare_spyre import (
                        embed_compare_spyre,
                    )

                    mismatches, _ = _compare_with_execution(
                        embed_compare_spyre, model_id, result
                    )
    except Exception as e:
        err: str = (
            f"{type(e).__name__}: {e}\n"
            f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
        )
        result["error"] = err
        result["failure_category"] = _classify_failure(
            err, FAILURE_CATEGORY_TEST_EXECUTION_EXCEPTION
        )
    finally:
        result["correct"] = not mismatches
        result["load"] = load_on_cpu
        if result["failure_category"] is None and load_on_cpu and not result["correct"]:
            result["failure_category"] = FAILURE_CATEGORY_VERIFICATION_FAILED
        return result


def _compare_with_execution(
    compare: Callable[[str], tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    model_id: str,
    result: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from tests.spyre.weekly_generation.spyre_execution import collect_spyre_execution

    with collect_spyre_execution() as execution:
        try:
            return compare(model_id)
        finally:
            result["fully_on_spyre"] = execution.fully_on_spyre
            result["cpu_ops"] = tuple(sorted(execution.cpu_ops))


def _load_on_cpu(
    model_path: str,
    model_type: ModelType,
    adapter: types.ModuleType | None = None,
) -> tuple[bool, str | None]:
    """Try to load *model_path* on CPU. Returns ``(loaded, error_message)``.

    Vision loads the stock checkpoint only (``load_ref_model``, the loader the stock
    CPU reference uses), never ``AutoSpyreModelForImageTextToText``: that runs
    ``prepare_for_spyre``, whose global patches (e.g. Gemma 4's RMSNorm) would then
    leak into the stock reference computed next in this process, and whose own
    errors would be misreported as a CPU-load failure. Preparation happens in the
    Spyre stage of ``vlm_compare_spyre``, after the reference.

    ``error_message`` is ``None`` on success. On failure, it carries a
    ``"ExcType: message\\n<tail traceback>"`` string that the caller can
    stash into the row's ``error`` field. Transient HF 5xx propagate — the
    driver retries at a higher level.
    """
    import hf_adapters.hf_common as _hf_common
    from hf_adapters import AutoSpyreModelForCausalLM
    from hf_adapters.auto_spyre_model import AutoSpyreModel

    _orig_device = _hf_common.DEVICE  # save
    _hf_common.DEVICE = "cpu"  # patch
    try:
        model = None
        match model_type:
            case ModelType.EMBEDDING:
                model = AutoSpyreModel.from_pretrained(model_path)
            case ModelType.GENERATIVE:
                model = AutoSpyreModelForCausalLM.from_pretrained(model_path)
            case ModelType.VISION:
                from transformers import AutoModelForImageTextToText

                from tests.conftest import load_ref_model

                model = load_ref_model(
                    model_path=model_path,
                    adapter_mod=adapter,
                    auto_model_cls=AutoModelForImageTextToText,
                )

        return model is not None, None
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code >= 500:
            raise
        err: str = (
            f"{type(e).__name__}: {e}\n"
            f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
        )
        print(f"_load_on_cpu exception - {e}")
        return False, err
    except Exception as e:
        err = (
            f"{type(e).__name__}: {e}\n"
            f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
        )
        print(f"_load_on_cpu exception - {e}")
        return False, err
    finally:
        _hf_common.DEVICE = _orig_device  # restore


def _cpu_generate(model_path: str) -> tuple[bool, str | None]:
    """Run a single-prompt HF ``generate()`` on CPU for *model_path*.

    Separate from ``_load_on_cpu``: load succeeding tells us the checkpoint
    is well-formed, generate succeeding tells us the forward pass runs
    end-to-end (catches lazy shape errors, tokenizer/config mismatches, and
    custom-code bugs that don't surface at ``from_pretrained`` time).

    Returns ``(ok, error_message)`` with the same convention as
    ``_load_on_cpu``.
    """
    import hf_adapters.hf_common as _hf_common
    from tests.cpu._generate_helpers import simple_generate

    _orig_device = _hf_common.DEVICE
    _hf_common.DEVICE = "cpu"
    try:
        simple_generate(model_path=model_path)
        return True, None
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code >= 500:
            raise
        err: str = (
            f"{type(e).__name__}: {e}\n"
            f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
        )
        print(f"_cpu_generate exception - {e}")
        return False, err
    except Exception as e:
        err = (
            f"{type(e).__name__}: {e}\n"
            f"{''.join(_traceback.format_exc().splitlines(keepends=True)[-6:])}"
        )
        print(f"_cpu_generate exception - {e}")
        return False, err
    finally:
        _hf_common.DEVICE = _orig_device
