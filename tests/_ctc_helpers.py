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

"""Shared Parakeet speech-recognition checks for the CPU and Spyre test lanes.

Compares ``AutoSpyreModelForCTC`` / ``AutoSpyreModelForRNNT`` /
``AutoSpyreModelForTDT`` against the stock fp32 CPU model on synthetic,
speech-like audio (windowing, padding and batching cases) and on one real
utterances (``speech_samples``), whose transcripts are compared word by word.
"""

from __future__ import annotations

import gc
import math
import re
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModelForCTC,
    AutoModelForRNNT,
    AutoModelForTDT,
    AutoProcessor,
)

SAMPLE_RATE = 16000
DEFAULT_MIN_ID_AGREEMENT = 0.98
DEFAULT_SPYRE_MAX_TOKEN_EDIT_RATIO = 0.05
#: Real speech: five English clips, 16 kHz mono 16-bit WAV (read with ``wave``, no
#: audio library), each shorter than one encoder window. Downloaded on first use and
#: cached by ``huggingface_hub``, like the VLM tests' sample images. ``text`` is what
#: is spoken.
_DOCS = "huggingface/documentation-images"
SPEECH_CLIPS: list[dict] = [
    {  # podcast-style conversation
        "repo_id": "hf-internal-testing/dummy-audio-samples",
        "filename": "en-Alice_woman.wav",
        "text": "so just to clarify we've had nineteen to twenty year olds on our "
        "podcast so far and if you don't mind me asking how old are you",
    },
    {  # LibriSpeech audiobook utterance
        "repo_id": "hf-internal-testing/dummy-audio-samples",
        "filename": "librispeech_mr_quilter.wav",
        "text": "mister quilter is the apostle of the middle classes and we are "
        "glad to welcome his gospel",
    },
    {  # news, proper nouns
        "repo_id": _DOCS,
        "filename": "blog/open_asr_leaderboard/proper_noun.wav",
        "text": "he's in quincy massachusetts getting slammed from more than two "
        "feet of snow from this storm",
    },
    {  # short read sentence
        "repo_id": _DOCS,
        "filename": "blog/speecht5/speech_original.wav",
        "text": "a man said to the universe sir i exist",
    },
    {  # conversational
        "repo_id": _DOCS,
        "filename": "blog/open_asr_leaderboard/conv.wav",
        "text": "could be a bit of both yeah probably a little bit of both but "
        "last year there was a warm",
    },
]
#: Word error rate each stock transcript may have against its clip's ``text``: a
#: sanity check on the clip and the stock pipeline, not a test of the adapter (on
#: the conversational clip the stock models drop a word or two).
STOCK_MAX_WER = 0.15
#: Stock HF class per transducer ``head`` in the registry.
STOCK_TRANSDUCER = {"rnnt": AutoModelForRNNT, "tdt": AutoModelForTDT}
# Last encoder frames of a window: they lack the right context the stock model has.
WINDOW_EDGE_FRAMES = 8


def _registry_value(
    models: dict[str, dict], model_path: str, key: str, default: float
) -> float:
    """A per-model threshold from the registry entry for ``model_path``, or ``default``."""
    for info in models.values():
        if info["path"] == model_path:
            value: float = info.get(key, default)
            return value
    return default


def id_agreement_floor(models: dict[str, dict], model_path: str) -> float:
    """Per-model greedy-id agreement floor from the registry, or the default."""
    return _registry_value(
        models, model_path, "min_id_agreement", DEFAULT_MIN_ID_AGREEMENT
    )


def long_audio_id_agreement_floor(models: dict[str, dict], model_path: str) -> float:
    """Per-model greedy-id agreement floor for audio longer than one window."""
    return _registry_value(
        models, model_path, "min_long_audio_id_agreement", DEFAULT_MIN_ID_AGREEMENT
    )


def spyre_token_edit_ceiling(models: dict[str, dict], model_path: str) -> float:
    """Per-model ceiling on Spyre-vs-stock token edits (per stock token), or the default."""
    return _registry_value(
        models,
        model_path,
        "spyre_max_token_edit_ratio",
        DEFAULT_SPYRE_MAX_TOKEN_EDIT_RATIO,
    )


def speech_samples() -> list[tuple[str, np.ndarray, str]]:
    """``(name, audio, text)`` for each of ``SPEECH_CLIPS``: 16 kHz mono float32."""
    clips = []
    for clip in SPEECH_CLIPS:
        path = hf_hub_download(
            repo_id=clip["repo_id"], filename=clip["filename"], repo_type="dataset"
        )
        with wave.open(path) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (
                SAMPLE_RATE,
                1,
                2,
            ), clip["filename"]
            pcm = w.readframes(w.getnframes())
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        clips.append((clip["filename"].rsplit("/", 1)[-1], audio, clip["text"]))
    return clips


def _words(text: str) -> list[str]:
    """Lowercase words without punctuation (TDT writes capitals and punctuation)."""
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance over the reference length, after ``_words``."""
    ref, hyp = _words(reference), _words(hypothesis)
    return _edit_distance(hyp, ref) / max(len(ref), 1)


def check_speech(
    model_path: str,
    clips: list[tuple[str, np.ndarray, str]],
    ref_texts: list[str],
    texts: list[str],
    cos: torch.Tensor,
    *,
    mean_cosine: float,
    min_cosine: float,
    max_wer: float,
) -> None:
    """Assert the adapter matches stock on ``speech_samples``.

    Each stock transcript must be non-empty and within ``STOCK_MAX_WER`` of its
    clip's text. The adapter's transcripts, pooled over all clips, must be within
    ``max_wer`` word error rate of stock's; ``cos`` (per-frame cosine of logits or
    encoder features against stock on the frames stock marks valid, all clips
    concatenated) must meet the floors.
    """
    edits = words = 0
    for (name, _, text), ref_text, hyp in zip(clips, ref_texts, texts, strict=True):
        stock_wer = word_error_rate(text, ref_text)
        ref_words = _words(ref_text)
        clip_edits = _edit_distance(_words(hyp), ref_words)
        edits, words = edits + clip_edits, words + len(ref_words)
        print(
            f"\n[{model_path} speech {name}] stock WER vs text {stock_wer:.3f}, "
            f"adapter edits vs stock {clip_edits}\n  stock:   {ref_text!r}"
            + (f"\n  adapter: {hyp!r}" if hyp != ref_text else "")
        )
        assert ref_words, f"stock transcript of {name} is empty"
        assert stock_wer <= STOCK_MAX_WER, (name, stock_wer, ref_text)
    wer = edits / max(words, 1)
    print(
        f"[{model_path} speech] adapter WER vs stock {wer:.3f} ({edits}/{words} "
        f"words) | cosine mean/min {cos.mean():.5f}/{cos.min():.5f}"
    )
    assert wer <= max_wer, (wer, edits, words)
    assert cos.mean().item() >= mean_cosine
    assert cos.min().item() >= min_cosine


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
    speech_min_cosine: float,
    max_speech_wer: float,
) -> None:
    """Assert the Spyre-path CTC model matches the stock fp32 CPU model.

    Single 8 s clip (one encoder window): per-frame logit cosine and greedy-id
    agreement. Padded batch of two clips: the unpadded item equals its single
    run, and the padded item's tail is the blank (pad) token. Real speech
    (``speech_samples``): transcripts and logits against stock (``check_speech``).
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

    clips = speech_samples()
    speech = [
        processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        for _, audio, _ in clips
    ]

    ref = AutoModelForCTC.from_pretrained(
        model_path, dtype=torch.float32, device_map="cpu"
    ).eval()
    with torch.no_grad():
        ref_logits = ref(**single).logits.float()
        ref_ids = ref.generate(**single)
        ref_speech_logits = [ref(**x).logits.float()[0] for x in speech]
        # Stock's own valid encoder frames per clip (its last frame can be padding).
        speech_real = [
            int(
                ref._get_output_attention_mask(
                    x["attention_mask"], target_length=lg.shape[0]
                ).sum()
            )
            for x, lg in zip(speech, ref_speech_logits, strict=True)
        ]
        ref_speech_texts = [
            processor.batch_decode(ref.generate(**x), skip_special_tokens=True)[0]
            for x in speech
        ]
    del ref
    gc.collect()

    model = load_spyre_model(model_path)
    out = model(**single)
    ids = model.generate(**single)
    tuple_logits = model(**single, return_dict=False)[0]
    batch_ids = model.generate(**batch)
    pad_id = model.config.pad_token_id
    speech_logits = [model(**x).logits.float()[0] for x in speech]
    speech_texts = [
        processor.batch_decode(model.generate(**x), skip_special_tokens=True)[0]
        for x in speech
    ]
    del model
    gc.collect()

    logits = out.logits.float()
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
    assert torch.equal(tuple_logits.float(), logits)

    assert torch.equal(batch_ids[0, : ids.shape[1]], ids[0])
    short_inputs = processor(short_clip, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    short_frames = int(short_inputs["attention_mask"].sum())
    assert short_frames < batch["input_features"].shape[1]
    tail = batch_ids[1, -10:]
    assert torch.all(tail == pad_id), tail

    check_speech(
        model_path,
        clips,
        ref_speech_texts,
        speech_texts,
        F.cosine_similarity(
            torch.cat([lg[:n] for lg, n in zip(speech_logits, speech_real)]),
            torch.cat([lg[:n] for lg, n in zip(ref_speech_logits, speech_real)]),
            dim=-1,
        ),
        mean_cosine=mean_cosine,
        min_cosine=speech_min_cosine,
        max_wer=max_speech_wer,
    )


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


def check_cpu_parts_exact(model, ref) -> None:
    """Dtypes as stock HF: the CPU submodules equal ``ref`` (stock loaded with the
    same arguments) in dtype and value, and the Spyre layers are ``ref``'s
    weights cast once to the Spyre dtype."""
    for path in model._spyre_cpu_submodules:
        sub, ref_sub = model.get_submodule(path), ref.get_submodule(path)
        mine = {**dict(sub.named_parameters()), **dict(sub.named_buffers())}
        theirs = {**dict(ref_sub.named_parameters()), **dict(ref_sub.named_buffers())}
        assert mine and mine.keys() == theirs.keys(), path
        for name, t in mine.items():
            assert t.device.type == "cpu", f"{path}.{name}"
            assert t.dtype == theirs[name].dtype, f"{path}.{name}"
            assert torch.equal(t, theirs[name]), f"{path}.{name}"
    w = model.encoder.layers[0].feed_forward1.linear1.weight
    ref_w = ref.encoder.layers[0].feed_forward1.linear1.weight
    assert w.dtype in (torch.bfloat16, torch.float16)
    assert torch.equal(w.cpu(), ref_w.to(w.dtype))


def spyre_layer_dtype(model) -> torch.dtype:
    """Dtype of the encoder layers on Spyre (read from one of their weights)."""
    dtype: torch.dtype = model.encoder.layers[0].feed_forward1.linear1.weight.dtype
    return dtype


class LastModelCache:
    """Keeps the models of the last ``model_path`` only, so tests parametrized by
    ``model_path`` (including ``--model-path`` overrides) share one load per path
    without holding several checkpoints in memory."""

    def __init__(self, load):
        self._load = load
        self._key: str | None = None
        self._value = None

    def get(self, model_path: str):
        if model_path != self._key:
            self.clear()
            self._value, self._key = self._load(model_path), model_path
        return self._value

    def clear(self) -> None:
        import gc

        self._key = self._value = None
        gc.collect()


def check_short_clip(model, ref, processor, *, mean_cosine: float, min_cosine: float):
    """2.5 s clip in a 10.24 s window: mostly padding, which must be masked as stock.

    Compares encoder hidden states on the real frames against the stock encoder
    run with its attention mask, for any Parakeet head.
    """
    from hf_adapters import hf_parakeet

    inputs = processor(
        synthetic_audio(2.5, seed=4), sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )
    feats, mask = inputs["input_features"], inputs["attention_mask"]
    hidden = hf_parakeet.encode(model, feats, mask).float()
    with torch.no_grad():
        ref_hidden = ref.encoder(input_features=feats, attention_mask=mask)
    ref_hidden = ref_hidden.last_hidden_state.float()
    real = int(
        ref._get_output_attention_mask(mask, target_length=hidden.shape[1]).sum()
    )
    cos = F.cosine_similarity(hidden[0, :real], ref_hidden[0, :real], dim=-1)
    window = hf_parakeet.subsampled_length(model, hf_parakeet.WINDOW_FRAMES)
    print(
        f"\n[short clip 2.5 s] real frames {real} of a {window}-frame window | "
        f"hidden cosine mean/min {cos.mean():.5f}/{cos.min():.5f}"
    )
    assert real < window // 2  # most of the window is padding
    assert cos.mean().item() >= mean_cosine
    assert cos.min().item() >= min_cosine


def _strip(seq: torch.Tensor, pad_id: int) -> list[int]:
    return [t for t in seq.tolist() if t != pad_id]


def _edit_distance(a: Sequence[object], b: Sequence[object]) -> int:
    """Levenshtein distance between two token or word sequences."""
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = (
                d[j],
                min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])),
            )
    return d[len(b)]


def compare_transducer(
    model_path: str,
    head: str,
    load_spyre_model: Callable[[str], torch.nn.Module],
    *,
    mean_cosine: float,
    min_cosine: float,
    max_token_edit_ratio: float,
    speech_min_cosine: float,
    max_speech_wer: float,
) -> None:
    """Assert the Spyre-path RNN-T/TDT model matches the stock fp32 CPU model.

    8 s clip: encoder features (``get_audio_features`` pooler output) by cosine on
    real frames, and greedy token sequences from the stock decoding loop within
    ``max_token_edit_ratio`` edits per stock token (0 = identical). Padded batch
    of two clips: the unpadded item equals its single run exactly. Real speech
    (``speech_samples``): transcripts and encoder features against stock
    (``check_speech``).
    """
    stock_cls = STOCK_TRANSDUCER[head]
    processor = AutoProcessor.from_pretrained(model_path)
    long_clip, short_clip = synthetic_audio(8.0), synthetic_audio(3.0, seed=1)
    single = processor(long_clip, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    batch = processor(
        [long_clip, short_clip],
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    clips = speech_samples()
    speech = [
        processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        for _, audio, _ in clips
    ]

    ref = stock_cls.from_pretrained(model_path, dtype=torch.float32).eval()
    with torch.no_grad():
        ref_feat = ref.get_audio_features(**single)
        ref_seq = ref.generate(**single).sequences
        ref_speech_out = [ref.get_audio_features(**x) for x in speech]
        ref_speech_feats = [o.pooler_output.float()[0] for o in ref_speech_out]
        # Stock's own valid encoder frames per clip (its last frame can be padding).
        speech_real = [int(o.attention_mask.sum()) for o in ref_speech_out]
        ref_speech_texts = [
            processor.batch_decode(
                ref.generate(**x).sequences, skip_special_tokens=True
            )[0]
            for x in speech
        ]
    pad_id = ref.config.pad_token_id
    del ref
    gc.collect()

    model = load_spyre_model(model_path)
    feat = model.get_audio_features(**single)
    seq = model.generate(**single).sequences
    batch_seq = model.generate(**batch).sequences
    speech_feats = [
        model.get_audio_features(**x).pooler_output.float()[0] for x in speech
    ]
    speech_texts = [
        processor.batch_decode(model.generate(**x).sequences, skip_special_tokens=True)[
            0
        ]
        for x in speech
    ]
    del model
    gc.collect()

    real = int(ref_feat.attention_mask.sum())
    assert feat.attention_mask is not None and int(feat.attention_mask.sum()) == real
    cos = F.cosine_similarity(
        feat.pooler_output[0, :real].float(),
        ref_feat.pooler_output[0, :real].float(),
        dim=-1,
    )
    tokens, ref_tokens = _strip(seq[0], pad_id), _strip(ref_seq[0], pad_id)
    edits = _edit_distance(tokens, ref_tokens)
    print(
        f"\n[{model_path}] encoder-feature cosine mean/min {cos.mean():.5f}/"
        f"{cos.min():.5f} | tokens spyre {len(tokens)} / stock {len(ref_tokens)}, "
        f"edits {edits}"
    )
    assert torch.isfinite(feat.pooler_output).all()
    assert cos.mean().item() >= mean_cosine
    assert cos.min().item() >= min_cosine
    assert edits <= max_token_edit_ratio * len(ref_tokens), (edits, len(ref_tokens))
    assert _strip(batch_seq[0], pad_id) == tokens

    check_speech(
        model_path,
        clips,
        ref_speech_texts,
        speech_texts,
        F.cosine_similarity(
            torch.cat([f[:n] for f, n in zip(speech_feats, speech_real)]),
            torch.cat([f[:n] for f, n in zip(ref_speech_feats, speech_real)]),
            dim=-1,
        ),
        mean_cosine=mean_cosine,
        min_cosine=speech_min_cosine,
        max_wer=max_speech_wer,
    )
