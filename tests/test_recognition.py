import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from senses_hearing.recognition import (
    BackendUnavailable,
    FasterWhisperBackend,
    RecognitionError,
    VocabularyBackend,
    create_backend,
    read_pcm16_wav,
)


def write_wav(path, *, rate=16000, channels=1, samples=None):
    samples = np.zeros(1600, dtype="<i2") if samples is None else samples
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples.tobytes())


class FakeWord:
    start, end, word, probability = 0.1, 0.3, " hello", 0.92


class FakeSegment:
    start, end, text = 0.0, 0.5, " hello world"
    avg_logprob, no_speech_prob = -0.15, 0.01
    words = [FakeWord()]


class FakeInfo:
    language, language_probability = "en", 0.98


class RecognitionTests(unittest.TestCase):
    def test_wav_reader_accepts_mono_pcm16(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            write_wav(path)
            self.assertEqual(read_pcm16_wav(path).shape, (1600,))

    def test_wav_reader_rejects_wrong_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            write_wav(path, rate=8000)
            with self.assertRaisesRegex(RecognitionError, "16000 Hz"):
                read_pcm16_wav(path)

    def test_wav_reader_rejects_stereo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            write_wav(path, channels=2, samples=np.zeros(3200, dtype="<i2"))
            with self.assertRaisesRegex(RecognitionError, "mono"):
                read_pcm16_wav(path)

    def test_whisper_refuses_remote_model_identifier(self):
        with self.assertRaisesRegex(RecognitionError, "local model directory"):
            FasterWhisperBackend("small")

    def test_whisper_requires_model_files(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RecognitionError, "model.bin"):
                FasterWhisperBackend(folder)

    def test_whisper_reports_missing_optional_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.bin").touch()
            Path(folder, "config.json").write_text("{}")
            with patch.dict(sys.modules, {"faster_whisper": None}):
                with self.assertRaises(BackendUnavailable):
                    FasterWhisperBackend(folder)

    def test_whisper_transcribes_with_language_detection(self):
        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs

            def transcribe(self, audio, **kwargs):
                self.audio, self.options = audio, kwargs
                return iter([FakeSegment()]), FakeInfo()

        module = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / "model"
            model_path.mkdir()
            Path(model_path, "model.bin").touch()
            Path(model_path, "config.json").write_text("{}")
            wav_path = Path(folder) / "speech.wav"
            write_wav(wav_path)
            with patch.dict(sys.modules, {"faster_whisper": module}):
                backend = FasterWhisperBackend(model_path)
                result = backend.transcribe(wav_path)
        self.assertEqual(result["language"], "en")
        self.assertAlmostEqual(result["language_probability"], 0.98)
        self.assertEqual(result["segments"][0]["text"], "hello world")
        self.assertEqual(result["segments"][0]["words"][0]["text"], " hello")

    def test_whisper_validates_language_before_audio_io(self):
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / "model"
            model_path.mkdir()
            Path(model_path, "model.bin").touch()
            Path(model_path, "config.json").write_text("{}")
            module = types.SimpleNamespace(WhisperModel=lambda *a, **k: object())
            with patch.dict(sys.modules, {"faster_whisper": module}):
                backend = FasterWhisperBackend(model_path)
                with self.assertRaises(ValueError):
                    backend.transcribe("unused", language="english")

    def test_lightweight_backend_remains_explicitly_constrained(self):
        backend = VocabularyBackend([("example", np.ones((20, 13)))])
        self.assertEqual(backend.name, "mfcc-dtw")

    def test_factory_rejects_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, "unknown recognition backend"):
            create_backend("cloud")


if __name__ == "__main__":
    unittest.main()
