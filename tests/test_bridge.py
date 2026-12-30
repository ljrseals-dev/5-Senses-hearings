import json
import pathlib
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
import wave
from http.server import ThreadingHTTPServer

import numpy as np
from senses_hearing import bridge


def wav(path):
    f = np.linspace(300, 2000, 8000)
    tone = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / 16000)
    x = np.concatenate([np.zeros(4000), tone, np.zeros(8000)])
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return pathlib.Path(path).read_bytes()


class T(unittest.TestCase):
    def test_train_hear_recall_and_origin_check(self):
        with tempfile.TemporaryDirectory() as folder:
            previous_root = bridge.ROOT
            bridge.ROOT = pathlib.Path(folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), bridge.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            audio = wav(folder + "/a.wav")

            def call(path, data=None, **headers):
                req = urllib.request.Request(base + path, data, headers)
                return json.load(urllib.request.urlopen(req))

            try:
                audio_header = {"Content-Type": "audio/wav"}
                # Consent is enforced by the server, not just by the browser UI.
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    call("/train?word=gate", audio, **audio_header)
                self.assertEqual(denied.exception.code, 403)

                consent_headers = {
                    "Content-Type": "audio/wav",
                    "X-Recording-Consent": "granted",
                }
                self.assertEqual(
                    call("/train?word=gate", audio, **consent_headers)["samples"], 1
                )
                out = call("/hear?save=1", audio, **consent_headers)
                self.assertEqual(out["heard"][0]["text"], "gate")
                self.assertTrue((bridge.ROOT / out["audio"]).stat().st_size > 0)
                self.assertEqual(call("/recall?q=gate")[0]["text"], "gate")

                with self.assertRaises(urllib.error.HTTPError) as cross_origin:
                    call(
                        "/train?word=x",
                        audio,
                        Origin="http://evil.example",
                        **consent_headers,
                    )
                self.assertEqual(cross_origin.exception.code, 403)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                bridge.ROOT = previous_root
