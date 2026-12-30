import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from senses_hearing.speaker import (
    OnnxSpeakerEmbedder,
    SpeakerDiarizer,
    SpeakerError,
    SpeakerRegistry,
)


class FakeInput:
    name = "waveform"


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.feed = None

    def get_inputs(self):
        return [FakeInput()]

    def run(self, outputs, feed):
        self.feed = feed
        return [np.array([[3.0, 4.0]], dtype=np.float32)]


class SpeakerTests(unittest.TestCase):
    def test_onnx_embedder_requires_local_onnx_file(self):
        with self.assertRaisesRegex(SpeakerError, "local .onnx"):
            OnnxSpeakerEmbedder("missing-model")

    def test_onnx_embedder_loads_local_model_and_normalizes(self):
        module = types.SimpleNamespace(InferenceSession=FakeSession)
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "speaker.onnx"
            model.touch()
            with patch.dict(sys.modules, {"onnxruntime": module}):
                embedder = OnnxSpeakerEmbedder(model)
                vector = embedder.embed(np.ones(16000, dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)
        self.assertEqual(vector.shape, (2,))

    def test_enrollment_requires_explicit_consent(self):
        registry = SpeakerRegistry(sqlite3.connect(":memory:"))
        with self.assertRaises(PermissionError):
            registry.enroll("speaker-a", [1, 0], explicit_consent=False)
        registry.close = None
        registry.db.close()

    def test_enrolled_labels_are_user_chosen_and_unknown_is_rejected(self):
        db = sqlite3.connect(":memory:")
        registry = SpeakerRegistry(db)
        registry.enroll("family-label-a", [1, 0], explicit_consent=True)
        matched = registry.identify([1, 0], threshold=0.8)
        unknown = registry.identify([0, 1], threshold=0.8)
        self.assertEqual(matched["speaker"], "family-label-a")
        self.assertTrue(matched["matched"])
        self.assertEqual(unknown["speaker"], "unknown")
        self.assertFalse(unknown["matched"])
        self.assertEqual(registry.labels(), ["family-label-a"])
        self.assertTrue(registry.remove("family-label-a"))
        db.close()

    def test_anonymous_diarization_creates_session_local_labels(self):
        class Embedder:
            def embed(self, audio):
                return [1, 0] if float(np.mean(audio)) < 0.5 else [0, 1]

        diarizer = SpeakerDiarizer(
            Embedder(), window_seconds=1.0, hop_seconds=1.0,
            similarity_threshold=0.8,
        )
        audio = np.concatenate([
            np.zeros(32000, dtype=np.float32),
            np.ones(16000, dtype=np.float32),
        ])
        segments = diarizer.diarize(audio)
        self.assertEqual([s["speaker"] for s in segments], ["speaker_1", "speaker_2"])
        self.assertAlmostEqual(segments[0]["end"], 2.0)
        self.assertAlmostEqual(segments[1]["start"], 2.0)

    def test_diarizer_rejects_invalid_sample_rate(self):
        diarizer = SpeakerDiarizer(object())
        with self.assertRaisesRegex(ValueError, "16 kHz"):
            diarizer.diarize(np.ones(1000), sample_rate=8000)


if __name__ == "__main__":
    unittest.main()
