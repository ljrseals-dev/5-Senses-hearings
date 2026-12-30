import tempfile
import unittest
from pathlib import Path

from senses_hearing.acoustic import LocalAudioEventClassifier, acoustic_category


class AcousticTests(unittest.TestCase):
    def test_category_mapping_is_conservative_and_separate(self):
        self.assertEqual(acoustic_category("Speech"), "speech")
        self.assertEqual(acoustic_category("Alarm siren"), "alarms")
        self.assertEqual(acoustic_category("Dog barking"), "animal_sounds")
        self.assertEqual(acoustic_category("Electric motor"), "mechanical_sounds")
        self.assertEqual(acoustic_category("Piano music"), "music")
        self.assertEqual(acoustic_category("Unmapped class label"), "environmental_sounds")
        self.assertEqual(acoustic_category(""), "unknown")

    def test_classifier_refuses_remote_or_missing_model_path(self):
        with self.assertRaisesRegex(ValueError, "local model directory"):
            LocalAudioEventClassifier("remote-model-name")

    def test_classifier_requires_safetensors_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "model.safetensors"):
                LocalAudioEventClassifier(folder)


if __name__ == "__main__":
    unittest.main()
