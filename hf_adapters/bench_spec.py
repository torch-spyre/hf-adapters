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

from __future__ import annotations

import functools
import inspect
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Callable, Optional, TypeVar

import torch
from torch.profiler import ProfilerActivity, profile, record_function

ENV_VAR = "SPYRE_BENCH_SPEC"
PHASES = ("prefill", "decode", "full_model")
SPEC_VERSION = 1
MAX_COUNT = 10_000
_ACTIVE: Optional["Recorder"] = None
_ALLOWED_KEYS = frozenset(
    {
        "version",
        "phase",
        "warmup",
        "iters",
        "max_new_tokens",
        "trace_dir",
        "profile_memory",
        "result_file",
        "meta",
    }
)


def _sync_device():
    if hasattr(torch, "spyre") and hasattr(torch.spyre, "synchronize"):
        print("synchronizing...")
        torch.spyre.synchronize()
        return
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
        try:
            print("synchronizing...")
            torch.accelerator.synchronize()
            return
        except Exception:
            pass


def active() -> Optional["Recorder"]:
    """The recorder for the ``generate()`` call in progress, else ``None``."""
    return _ACTIVE


class BenchSpecError(ValueError):
    """The spec is invalid, or the run did not produce the planned samples."""


@dataclass(frozen=True)
class BenchSpec:
    phase: str
    warmup: int
    iters: int
    max_new_tokens: Optional[int]
    trace_dir: Optional[Path]
    profile_memory: bool
    result_file: Path


def _int_field(spec, key, lower, upper):
    if key not in spec or spec[key] is None:
        return None
    value = spec[key]

    if isinstance(value, bool) or not isinstance(value, int):
        raise BenchSpecError(f"bench spec: {key!r} must be a non-empty integer")

    if not lower <= value <= upper:
        raise BenchSpecError(f"bench spec: {key!r} must be in [{lower}, {upper}]")
    return int(value)


def _path_field(spec, key, required):
    value = spec.get(key)

    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        raise BenchSpecError(f"bench spec: {key!r} must be a non-empty string")
    return Path(value).resolve()


def load_spec(path):
    import yaml  # type: ignore[import-untyped]

    try:
        with open(path, encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except (OSError, yaml.YAMLError):
        raise BenchSpecError(f"{ENV_VAR}: cannot read a valid YAML file") from None

    if not isinstance(raw, dict):
        raise BenchSpecError("bench spec: top level must be a mapping")

    unknown = sorted(str(k) for k in raw if k not in _ALLOWED_KEYS)
    if unknown:
        raise BenchSpecError(f"bench spec: unknown keys {unknown}")

    if raw.get("version") != SPEC_VERSION:
        raise BenchSpecError(f"bench spec: 'version' must be {SPEC_VERSION}")

    phase = raw.get("phase")
    if phase not in PHASES:
        raise BenchSpecError(f"bench spec: 'phase' must be one of {PHASES}")

    iters = _int_field(raw, "iters", 1, MAX_COUNT)
    if iters is None:
        raise BenchSpecError("bench spec: 'iters' is required")

    warmup = _int_field(raw, "warmup", 0, MAX_COUNT)
    profile_memory = raw.get("profile_memory", False)
    if not isinstance(profile_memory, bool):
        raise BenchSpecError("bench spec: 'profile_memory' must be a boolean")

    result_file = _path_field(raw, "result_file", required=True)
    assert result_file is not None

    return BenchSpec(
        phase=phase,
        warmup=1 if warmup is None else warmup,
        iters=iters,
        max_new_tokens=_int_field(raw, "max_new_tokens", 1, MAX_COUNT),
        trace_dir=_path_field(raw, "trace_dir", required=False),
        profile_memory=profile_memory,
        result_file=result_file,
    )


def token_budget(spec: BenchSpec, caller_max_new_tokens):
    if spec.phase == "prefill":
        return 1
    if spec.phase == "decode":
        return 1 + spec.warmup + spec.iters
    n = spec.max_new_tokens or caller_max_new_tokens
    if n is None:
        raise BenchSpecError(
            "bench spec: full_model needs 'max_new_tokens' in the spec or the call"
        )
    return int(n)


WARMUP = "warmup"
MEASURED = "measured"
_REGION_NAMES = PHASES


class Recorder:
    def __init__(self: Recorder, spec: BenchSpec) -> None:
        self.spec = spec
        self.samples_s: dict[str, list[float]] = {WARMUP: [], MEASURED: []}
        self._ttft_samples_s: dict[str, list[float]] = {WARMUP: [], MEASURED: []}
        self._request_started_at: float | None = None
        self.regions: dict[str, Counter[str]] = {WARMUP: Counter(), MEASURED: Counter()}
        self.trace_files: dict[str, Path] = {}
        self.stage = None  # Current stage: warmup or measured
        self._prof = None  # Current PyTorch profiler instance
        self._region = (
            None  # Currently active profiler region prefill decode full-model
        )

    @property
    def phase(self):
        return self.spec.phase

    def _first_measured_decode_step(self):
        return 1 + self.spec.warmup

    def _open_region(self, name: str):
        if self.stage is None:
            raise BenchSpecError(f"bench: {name!r} region opened outside a stage")
        self.regions[self.stage][name] += 1
        if self._prof is None:
            return
        self._region = record_function(name)
        self._region.__enter__()

    def end_region(self):
        if self._region is not None:
            region, self._region = self._region, None
            region.__exit__(None, None, None)

    def _stage_of_run(self, run):
        if run < self.spec.warmup:
            return WARMUP
        else:
            return MEASURED

    def enter_stage(self, stage):
        if self.stage == stage:
            return
        self.leave_stage()
        self.stage = stage
        if self.spec.trace_dir is None:
            return
        self._prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
            record_shapes=True,
            profile_memory=self.spec.profile_memory,
        )

        self._prof.start()

    def leave_stage(self):
        self.end_region()
        stage, self.stage = self.stage, None
        if self._prof is None:
            return
        prof, self._prof = self._prof, None
        prof.stop()
        assert self.spec.trace_dir is not None and stage is not None
        out_dir = self.spec.trace_dir / stage
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"hf_adapters_{self.phase}_{stage}_{os.getpid()}.pt.trace.json"
        prof.export_chrome_trace(str(path))
        self.trace_files[stage] = path

    def _record(self, seconds: float) -> None:
        assert self.stage is not None
        self.samples_s[self.stage].append(seconds)

    # ----------- prefill -----------
    @property
    def prefill_runs(self):
        if self.phase == "prefill":
            return self.spec.warmup + self.spec.iters
        return 1

    def replay(
        self,
        run_prefill: Callable[[], Any],
        reset_fn: Optional[Callable[[], Any]] = None,
    ):

        assert self.phase == "prefill", "replay() is the prefill phase only"
        out = None
        for run in range(self.prefill_runs):
            if reset_fn is not None:
                reset_fn()
                _sync_device()
            self.enter_stage(self._stage_of_run(run))
            self._open_region("prefill")
            t0 = time.perf_counter()
            try:
                out = run_prefill()
            finally:
                self.end_region()
            _sync_device()  # sync to force callback from device to cpu
            self._record(time.perf_counter() - t0)
        self.leave_stage()
        return out

    # --------- decode -----------
    def begin_step(self, iter: int):
        if self.phase != "decode" or iter == 0:
            return
        self._open_region("decode")

    def step(self, iter, seconds):
        if self.phase != "decode":
            return
        if iter > 0:
            self._record(seconds)

        nxt = iter + 1
        if nxt < self._first_measured_decode_step():
            self.enter_stage(WARMUP)
        elif len(self.samples_s[MEASURED]) < self.spec.iters:
            self.enter_stage(MEASURED)
        else:
            self.leave_stage()

    # ----------- complete cycle ---------------
    def time_call(self: Recorder, call: Callable[[], Any], run: int) -> Any:
        self.enter_stage(self._stage_of_run(run))
        self._open_region("full_model")
        t0 = time.perf_counter()
        self._request_started_at = t0
        try:
            return call()
        finally:
            self._request_started_at = None
            self.end_region()
            self._record(time.perf_counter() - t0)

    def record_first_token(self: Recorder) -> None:
        """Record when the first batch of output tokens is ready on the host."""
        started_at = self._request_started_at
        stage = self.stage
        if started_at is None or stage is None:
            raise BenchSpecError(
                "bench: first token recorded outside a pending request"
            )
        self._ttft_samples_s[stage].append(time.perf_counter() - started_at)
        self._request_started_at = None

    # ------------- RESULT ---------------------
    def close(self) -> None:
        """Always safe to call; stops a profiler left running by an error."""
        self.leave_stage()

    def _trace_region_counts(self, path: Path) -> Counter:
        with open(path, encoding="utf-8") as fh:
            events = json.load(fh).get("traceEvents", [])
        return Counter(
            e.get("name")
            for e in events
            if e.get("cat") == "user_annotation" and e.get("name") in _REGION_NAMES
        )

    def validate(self: Recorder) -> None:
        planned = {WARMUP: self.spec.warmup, MEASURED: self.spec.iters}
        for stage, n in planned.items():
            got = len(self.samples_s[stage])
            if got != n:
                raise BenchSpecError(
                    f"bench: {self.phase} planned {n} {stage} runs, recorded {got}"
                )
            if self.phase == "full_model":
                got_ttft = len(self._ttft_samples_s[stage])
                if got_ttft != n:
                    raise BenchSpecError(
                        f"bench: full_model planned {n} {stage} TTFT samples, recorded {got_ttft}"
                    )
            counts = [("hooks", self.regions[stage])]
            if stage in self.trace_files:
                counts.append(
                    ("trace", self._trace_region_counts(self.trace_files[stage]))
                )
            for source, c in counts:
                bad = {
                    k: c[k]
                    for k in _REGION_NAMES
                    if c[k] != (n if k == self.phase else 0)
                }
                if bad:
                    raise BenchSpecError(
                        f"bench: {self.phase} {stage} isolation check failed "
                        f"({source}: {bad}; expected {n} {self.phase!r} and no others)"
                    )

    def write_result(self: Recorder, tokens_per_call: int, calls: int) -> None:
        """Write request stats and additive ``ttft`` stats for full-model runs."""

        def stats(samples_s: list[float]) -> dict[str, list[float] | float]:
            ms = [s * 1000 for s in samples_s]
            if not ms:
                return {"samples_ms": []}
            mean = sum(ms) / len(ms)

            return {
                "samples_ms": ms,
                "mean_ms": mean,
                "min_ms": min(ms),
                "max_ms": max(ms),
                "std_ms": (sum((x - mean) ** 2 for x in ms) / len(ms)) ** 0.5,
            }

        measured = stats(self.samples_s[MEASURED])
        stages: dict[str, dict[str, object]] = {
            WARMUP: {
                **stats(self.samples_s[WARMUP]),
                "trace_file": _str_or_none(self.trace_files.get(WARMUP)),
            },
            MEASURED: {
                **measured,
                "trace_file": _str_or_none(self.trace_files.get(MEASURED)),
            },
        }
        data: dict[str, object] = {
            "phase": self.phase,
            "warmup": self.spec.warmup,
            "iters": self.spec.iters,
            "generate_calls": calls,
            "tokens_per_call": tokens_per_call,
            "prefill_runs_per_call": self.prefill_runs,
            "eos_disabled": True,
            **measured,
            "stages": stages,
        }
        if self.phase == "full_model":
            for stage, samples in self._ttft_samples_s.items():
                ttft = stats(samples)
                if samples:
                    ttft["median_ms"] = median(samples) * 1000
                stages[stage]["ttft"] = ttft
            data["ttft"] = stages[MEASURED]["ttft"]

        out = self.spec.result_file
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, out)


def _str_or_none(path: Optional[Path]) -> Optional[str]:
    return None if path is None else str(path)


F = TypeVar("F", bound=Callable[..., Any])


def bench_dispatch(generate_fn: F) -> F:
    sig = inspect.signature(generate_fn)

    @functools.wraps(generate_fn)
    def wrapper(*args, **kwargs):
        global _ACTIVE
        path = os.environ.get(ENV_VAR)
        if not path or _ACTIVE is not None:
            return generate_fn(*args, **kwargs)

        spec = load_spec(path)
        bound = sig.bind(*args, **kwargs)
        n = token_budget(spec, bound.arguments.get("max_new_tokens"))
        bound.arguments["max_new_tokens"] = n
        bound.arguments["min_new_tokens"] = n
        call = functools.partial(generate_fn, *bound.args, **bound.kwargs)

        rec = Recorder(spec)
        _ACTIVE = rec

        result = None
        try:
            if spec.phase == "full_model":
                calls = spec.warmup + spec.iters
                for run in range(calls):
                    result = rec.time_call(call, run)
            else:
                calls = 1
                result = call()

            rec.close()
            rec.validate()
            rec.write_result(n, calls)
        finally:
            rec.close()
            _ACTIVE = None
        return result

    return wrapper  # type: ignore[return-value]


def write_stats(samples_s):
    ms = [s * 1000 for s in samples_s]
    if not ms:
        return {"samples_ms": []}

    mean = sum(ms) / len(ms)
    return {
        "samples_ms": ms,
        "mean_ms": mean,
        "min_ms": min(ms),
        "max_ms": max(ms),
        "std_ms": (sum((x - mean) ** 2 for x in ms) / len(ms)) ** 0.5,
    }


def bench_encoder(prefill_fn: Callable):
    path = os.environ.get(ENV_VAR)
    if not path or _ACTIVE is not None:
        print("profiling is not activated")
        return

    spec = load_spec(path)

    def run_stage(stage, count):
        prof = None
        if spec.trace_dir is not None and count > 0:
            prof = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                record_shapes=True,
                profile_memory=spec.profile_memory,
            )
            prof.start()

        samples = []
        trace_path = None
        try:
            for _ in range(count):
                t0 = time.perf_counter()
                with record_function("prefill"):
                    prefill_fn()
                _sync_device()  # sync to force callback from device to cpu
                samples.append(time.perf_counter() - t0)
        finally:
            if prof is not None:
                prof.stop()
                out_dir = spec.trace_dir / stage
                out_dir.mkdir(parents=True, exist_ok=True)
                trace_path = (
                    out_dir
                    / f"hf_adapters_{spec.phase}_{stage}_{os.getpid()}.pt.trace.json"
                )
                prof.export_chrome_trace(str(trace_path))
        return samples, trace_path

    warmup_time, path_warmup = run_stage(WARMUP, spec.warmup)
    measured_time, path_measured = run_stage(MEASURED, spec.iters)

    data = {
        "phase": spec.phase,
        "warmup": spec.warmup,
        "iters": spec.iters,
        "stages": {
            WARMUP: {
                **write_stats(warmup_time),
                "trace_file": _str_or_none(path_warmup),
            },
            MEASURED: {
                **write_stats(measured_time),
                "trace_file": _str_or_none(path_measured),
            },
        },
    }

    out = spec.result_file
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, out)
