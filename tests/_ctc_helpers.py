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

"""Shared CTC (speech recognition) comparison for the CPU and Spyre test lanes.

Compares ``AutoSpyreModelForCTC`` against the stock fp32 CPU model on synthetic,
speech-like audio, so the tests need no dataset download.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCTC, AutoProcessor

SAMPLE_RATE = 16000
DEFAULT_MIN_ID_AGREEMENT = 0.98
# Last encoder frames of a window: they lack the right context the stock model has.
WINDOW_EDGE_FRAMES = 8


def id_agreement_floor(models: dict[str, dict], model_path: str) -> float:
    """Per-model greedy-id agreement floor from the registry, or the default."""
    for info in models.values():
        if info["path"] == model_path:
            floor: float = info.get("min_id_agreement", DEFAULT_MIN_ID_AGREEMENT)
            return floor
    return DEFAULT_MIN_ID_AGREEMENT


def synthetic_audio(seconds: float, seed: int = 0) -> np.ndarray:
    """A frequency-modulated tone with a harmonic and light noise."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    wave = (
        0.3 * np.sin(2 * math.pi * (200 + 80 * np.sin(2 * math.pi * 0.7 * t)) * t)
        + 0.1 * np.sin(2 * math.pi * 1200 * t)
        + 0.02 * rng.standard_normal(t.shape)
    )
    return wave.astype(np.float32)


def compare_ctc(
    model_path: str,
    load_spyre_model: Callable[[str], torch.nn.Module],
    *,
    mean_cosine: float,
    min_cosine: float,
    min_id_agreement: float,
) -> None:
    """Assert the Spyre-path CTC model matches the stock fp32 CPU model.

    Single 8 s clip (one encoder window): per-frame logit cosine and greedy-id
    agreement. Padded batch of two clips: the unpadded item equals its single
    run, and the padded item's tail is the blank (pad) token.
    """
    processor = AutoProcessor.from_pretrained(model_path)
    long_clip, short_clip = synthetic_audio(8.0), synthetic_audio(3.0, seed=1)
    single = processor(long_clip, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    batch = processor(
        [long_clip, short_clip],
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    ref = AutoModelForCTC.from_pretrained(
        model_path, dtype=torch.float32, device_map="cpu"
    ).eval()
    with torch.no_grad():
        ref_logits = ref(**single).logits.float()
        ref_ids = ref.generate(**single)
    del ref
    gc.collect()

    model = load_spyre_model(model_path)
    out = model(**single)
    ids = model.generate(**single)
    tuple_logits = model(**single, return_dict=False)[0]
    batch_ids = model.generate(**batch)
    pad_id = model.config.pad_token_id
    del model
    gc.collect()

    logits = out.logits
    assert logits.shape == ref_logits.shape, (logits.shape, ref_logits.shape)
    assert torch.isfinite(logits).all()
    cos = F.cosine_similarity(logits[0], ref_logits[0], dim=-1)
    agreement = (ids == ref_ids).float().mean().item()
    print(
        f"\n[{model_path}] logit cosine mean/min {cos.mean():.5f}/{cos.min():.5f}, "
        f"greedy-id agreement {agreement:.4f}"
    )
    assert cos.mean().item() >= mean_cosine
    assert cos.min().item() >= min_cosine
    assert agreement >= min_id_agreement
    assert torch.equal(tuple_logits, logits)

    assert torch.equal(batch_ids[0, : ids.shape[1]], ids[0])
    short_inputs = processor(short_clip, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    short_frames = int(short_inputs["attention_mask"].sum())
    assert short_frames < batch["input_features"].shape[1]
    tail = batch_ids[1, -10:]
    assert torch.all(tail == pad_id), tail


@dataclass
class WindowedRun:
    """Spyre-path vs stock logits for one clip, plus how many encoder windows ran."""

    cos: torch.Tensor  # per encoder frame
    ids_equal: torch.Tensor  # per encoder frame, greedy argmax equal
    windows: int
    first_window_frames: int


def run_windowed(model, ref, processor, audio: np.ndarray) -> WindowedRun:
    """Run one clip through the adapter and the stock fp32 model, counting windows."""
    from hf_adapters import hf_parakeet

    calls = []
    orig = hf_parakeet._run_backbone_forward

    def counting(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    hf_parakeet._run_backbone_forward = counting
    try:
        logits = model(**inputs).logits.float()
    finally:
        hf_parakeet._run_backbone_forward = orig
    with torch.no_grad():
        ref_logits = ref(**inputs).logits.float()
    assert logits.shape == ref_logits.shape, (logits.shape, ref_logits.shape)
    assert torch.isfinite(logits).all()
    return WindowedRun(
        cos=F.cosine_similarity(logits[0], ref_logits[0], dim=-1),
        ids_equal=(logits.argmax(-1) == ref_logits.argmax(-1))[0],
        windows=len(calls),
        first_window_frames=hf_parakeet.subsampled_length(
            model, hf_parakeet.WINDOW_FRAMES
        ),
    )


def check_long_audio(
    model,
    ref,
    processor,
    *,
    first_window_mean_cosine: float,
    first_window_min_cosine: float,
    min_id_agreement: float,
) -> None:
    """15 s clip: two encoder windows; the first matches stock, the whole stays close.

    The stock model attends over the whole clip while the adapter sees two
    independent 10.24 s windows, so only frames well inside the first window are
    held to the tight cosine bar; the last few frames of a window lack the right
    context the stock model has.
    """
    run = run_windowed(model, ref, processor, synthetic_audio(15.0, seed=2))
    inner = run.cos[: run.first_window_frames - WINDOW_EDGE_FRAMES]
    agreement = run.ids_equal.float().mean().item()
    print(
        f"\n[long audio 15 s] windows {run.windows} | first-window cosine mean/min "
        f"{inner.mean():.5f}/{inner.min():.5f} | all-frame cosine mean/min "
        f"{run.cos.mean():.5f}/{run.cos.min():.5f} | greedy-id agreement {agreement:.4f}"
    )
    assert run.windows == 2
    assert inner.mean().item() >= first_window_mean_cosine
    assert inner.min().item() >= first_window_min_cosine
    assert agreement >= min_id_agreement


def check_exact_window(model, ref, processor, *, min_cosine: float) -> None:
    """10.24 s clip: one window, and the extra feature frame the processor adds past
    the window is filled (not zero), matching stock on every output frame."""
    run = run_windowed(model, ref, processor, synthetic_audio(10.24, seed=3))
    print(
        f"\n[exact window 10.24 s] windows {run.windows} | frames {run.cos.numel()} | "
        f"cosine mean/min {run.cos.mean():.5f}/{run.cos.min():.5f}"
    )
    assert run.windows == 1
    assert run.cos.numel() > run.first_window_frames  # the case the fill handles
    assert run.cos.min().item() >= min_cosine
