import unittest
from senses_hearing.acceptance import transcript_metrics

class AcceptanceMetricTests(unittest.TestCase):
    def test_identical_transcript_is_zero_error(self):
        result = transcript_metrics("Hello, world!", "hello world")
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["cer"], 0.0)

    def test_substitution_is_counted(self):
        result = transcript_metrics("the quick fox", "the quiet fox")
        self.assertGreater(result["wer"], 0.0)
        self.assertGreater(result["cer"], 0.0)

    def test_empty_reference_is_guarded(self):
        result = transcript_metrics("", "extra words")
        self.assertEqual(result["wer"], 2.0)
        self.assertEqual(result["cer"], 11.0)

if __name__ == "__main__":
    unittest.main()
