import unittest
import numpy as np
from senses_hearing import asr


def tone(a, b, n=6400):
    f = np.linspace(a, b, n)
    return 0.3 * np.sin(2 * np.pi * np.cumsum(f) / asr.SR)


class T(unittest.TestCase):
    def test_matches_and_rejects(self):
        t = [("up", asr.mfcc(tone(300, 2000))), ("down", asr.mfcc(tone(2000, 300)))]
        self.assertEqual(asr.recognize(tone(320, 1950, 7000), t, 1e9), "up")
        self.assertEqual(asr.recognize(tone(1950, 320, 5800), t, 1e9), "down")
        self.assertIsNone(asr.recognize(tone(900, 900), t, 0.0))

    def test_silence_has_no_utterance(self):
        self.assertEqual(list(asr.utterances(np.zeros(16000))), [])
