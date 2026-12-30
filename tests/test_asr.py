import tempfile
import unittest

import numpy as np

from senses_hearing import asr


def tone(a, b, n=6400):
    f = np.linspace(a, b, n)
    return 0.3 * np.sin(2 * np.pi * np.cumsum(f) / asr.SR)


class T(unittest.TestCase):
    def test_matches_and_rejects(self):
        templates = [
            ("up", asr.mfcc(tone(300, 2000))),
            ("down", asr.mfcc(tone(2000, 300))),
        ]
        self.assertEqual(asr.recognize(tone(320, 1950, 7000), templates, 1e9), "up")
        self.assertEqual(asr.recognize(tone(1950, 320, 5800), templates, 1e9), "down")
        self.assertIsNone(asr.recognize(tone(900, 900), templates, 0.0))

    def test_silence_has_no_utterance(self):
        self.assertEqual(list(asr.utterances(np.zeros(16000))), [])

    def test_empty_templates_are_rejected_clearly(self):
        with self.assertRaisesRegex(ValueError, "no vocabulary templates"):
            asr.recognize(tone(300, 2000), [], 6.0)

    def test_invalid_rejection_threshold_is_rejected(self):
        template = [("up", asr.mfcc(tone(300, 2000)))]
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            asr.recognize(tone(300, 2000), template, float("nan"))

    def test_model_loader_validates_feature_shape(self):
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as model:
            model.write('[["word", [[1, 2]]]]')
            model.flush()
            with self.assertRaisesRegex(ValueError, "invalid feature shape"):
                asr.load(model.name)
