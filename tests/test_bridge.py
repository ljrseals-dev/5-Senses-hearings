import json, pathlib, tempfile, threading, unittest, urllib.request, urllib.error, wave
from http.server import ThreadingHTTPServer
import numpy as np
from senses_hearing import bridge


def wav(path):
    f = np.linspace(300, 2000, 8000)
    tone = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / 16000)
    x = np.concatenate([np.zeros(4000), tone, np.zeros(8000)])
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return pathlib.Path(path).read_bytes()


class T(unittest.TestCase):
    def test_train_hear_recall_and_origin_check(self):
        with tempfile.TemporaryDirectory() as folder:
            bridge.ROOT = pathlib.Path(folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), bridge.Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            audio = wav(folder + "/a.wav")

            def call(path, data=None, **headers):
                req = urllib.request.Request(base + path, data, headers)
                return json.load(urllib.request.urlopen(req))

            kind = {"Content-Type": "audio/wav"}
            self.assertEqual(call("/train?word=gate", audio, **kind)["samples"], 1)
            out = call("/hear?save=1", audio, **kind)
            self.assertEqual(out["heard"][0]["text"], "gate")
            self.assertTrue((bridge.ROOT / out["audio"]).stat().st_size > 0)
            self.assertEqual(call("/recall?q=gate")[0]["text"], "gate")
            with self.assertRaises(urllib.error.HTTPError):
                call("/train?word=x", audio, Origin="http://evil.example", **kind)
            server.shutdown(); server.server_close()
