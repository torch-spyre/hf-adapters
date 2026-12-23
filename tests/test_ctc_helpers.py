# Copyright 2026 The Torch-Spyre Authors.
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

"""speech_samples() must parse wave.readframes() output as native byte order.

CPython's ``wave`` module byteswaps ``readframes()`` output to the host's byte
order (``Lib/wave.py`` swaps when ``sys.byteorder == 'big'``), so the PCM bytes
are native, not the WAV file's little-endian. Parsing them with a hard-coded
``"<i2"`` swaps every sample a second time on big-endian hosts and the clip
becomes noise (issue #896: on s390x the stock transcripts came back empty).
"""

from unittest import mock

import numpy as np

from tests import _ctc_helpers as ctc


class _FakeWave:
    """Stands in for ``wave.open``: 16 kHz mono 16-bit, `pcm` returned verbatim."""

    def __init__(self, pcm: bytes):
        self._pcm = pcm

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def getframerate(self):
        return 16000

    def getnchannels(self):
        return 1

    def getsampwidth(self):
        return 2

    def getnframes(self):
        return len(self._pcm) // 2

    def readframes(self, nframes):
        return self._pcm[: nframes * 2]


_CLIP = {"repo_id": "some/dataset", "filename": "sub/clip.wav", "text": "ignored"}


def _speech_samples_with(pcm):
    with (
        mock.patch.object(ctc, "SPEECH_CLIPS", [_CLIP]),
        mock.patch.object(ctc, "dataset_revision", return_value="deadbeef"),
        mock.patch.object(ctc, "hf_hub_download", return_value="/unused"),
        mock.patch.object(ctc.wave, "open", return_value=_FakeWave(pcm)),
    ):
        return ctc.speech_samples()[0]


def test_speech_samples_parses_readframes_output_as_native_order():
    samples = np.array([0, 1, -1, 32767, -32768, 12345, -4321], dtype=np.int16)
    # What wave.readframes returns on this host: the samples in NATIVE byte order.
    name, audio, text = _speech_samples_with(samples.tobytes())
    assert (name, text) == ("clip.wav", "ignored")
    np.testing.assert_array_equal(audio, samples.astype(np.float32) / 32768.0)


def test_speech_samples_survives_a_big_endian_host():
    """The bug only exists on big-endian hosts, where '<' is not the native order.

    Simulate one on any machine: readframes() returns big-endian bytes, and a
    numpy stand-in parses NATIVE dtypes as big-endian (as real numpy would
    there). A hard-coded "<i2" still reads little-endian and returns noise.
    """
    samples = np.array([3, -7, 32767, -32768, 300, -301], dtype=np.int16)
    expected = samples.astype(np.float32) / 32768.0
    be_pcm = samples.astype(">i2").tobytes()  # readframes() output on the BE host

    real_frombuffer = np.frombuffer

    def be_host_frombuffer(buf, dtype=float, *args, **kwargs):
        d = np.dtype(dtype)
        explicit = isinstance(dtype, (str, bytes)) and str(dtype)[:1] in ("<", ">")
        if not explicit:
            d = d.newbyteorder(">")  # a native dtype is big-endian on this host
        return real_frombuffer(buf, d, *args, **kwargs)

    with mock.patch.object(np, "frombuffer", side_effect=be_host_frombuffer):
        _, audio, _ = _speech_samples_with(be_pcm)
    np.testing.assert_array_equal(audio, expected)
