import os
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
import unittest
from pathlib import Path
from unittest.mock import patch

from senses_hearing import local_app


class LocalAppTests(unittest.TestCase):
    def test_local_http_origin_and_consent_are_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            previous_root = local_app.ROOT
            local_app.ROOT = Path(folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), local_app.Handler)
            thread = __import__("threading").Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                cross_origin = urllib.request.Request(
                    base + "/api/config", headers={"Origin": "http://evil.example"}
                )
                with self.assertRaises(urllib.error.HTTPError) as denied_origin:
                    urllib.request.urlopen(cross_origin)
                self.assertEqual(denied_origin.exception.code, 403)

                request = urllib.request.Request(
                    base + "/api/recognize?backend=faster-whisper",
                    data=b"not-a-real-wav",
                    headers={"Content-Type": "audio/wav"},
                )
                with self.assertRaises(urllib.error.HTTPError) as denied_consent:
                    urllib.request.urlopen(request)
                self.assertEqual(denied_consent.exception.code, 403)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                local_app.ROOT = previous_root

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
