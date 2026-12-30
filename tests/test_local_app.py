import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from senses_hearing import local_app


class LocalAppTests(unittest.TestCase):
    def test_whisper_is_not_advertised_without_explicit_model_path(self):
        fake = types.SimpleNamespace()
        with patch.dict(sys.modules, {"faster_whisper": fake}), patch.dict(
            os.environ, {}, clear=True
        ):
            self.assertNotIn("faster-whisper", local_app.available_backends())

    def test_whisper_requires_explicit_local_model_path(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "SENSES_HEARING_WHISPER_MODEL"):
                local_app.recognize_wav("unused.wav", "faster-whisper", None)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not available"):
            local_app.recognize_wav("unused.wav", "cloud", None)

    def test_whisper_backend_advertised_only_when_model_directory_and_runtime_exist(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace()}), patch.dict(
                os.environ, {"SENSES_HEARING_WHISPER_MODEL": folder}, clear=True
            ):
                self.assertIn("faster-whisper", local_app.available_backends())


if __name__ == "__main__":
    unittest.main()
