"""Local microphone bridge: python -m senses_hearing.bridge [PORT] (127.0.0.1 only)."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import HearingMemory, asr

ROOT = pathlib.Path.cwd()
MAX_BYTES = 44 + asr.SR * 2 * 30  # 30 seconds of 16-bit mono PCM
MAX_WORD_CHARS = 40
LOCK = threading.Lock()
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "vendor/perception_codec"))


def train(word, wav_path):
    model = ROOT / "words.json"
    templates = asr.load(model) if model.exists() else []
    templates.append((word, asr.features(asr.read_wav(wav_path))))
    tmp = model.with_suffix(".tmp")
    tmp.write_text(json.dumps([(w, t.tolist()) for w, t in templates]), encoding="utf-8")
    tmp.replace(model)
    return {"word": word, "samples": sum(w == word for w, _ in templates)}


def hear(wav_path, save):
    model = ROOT / "words.json"
    if not model.exists():
        raise ValueError("teach at least one word first")
    templates, x = asr.load(model), asr.read_wav(wav_path)
    session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    memory, found = HearingMemory(str(ROOT / "memory.db")), []
    try:
        for a, b in asr.utterances(x):
            word = asr.recognize(x[a:b], templates, 6.0)
            if word:
                seg = {"start": a / asr.SR, "end": b / asr.SR, "text": word}
                memory.add(seg, session)
                found.append(seg)
    finally:
        memory.db.close()
    saved = None
    if save:
        import perception_codec_5_6 as codec  # optional; requires scipy
        (ROOT / "audio").mkdir(exist_ok=True)
        saved = f"audio/{session}.pcd6"
        with contextlib.redirect_stdout(io.StringIO()):
            codec.encode_wav(wav_path, str(ROOT / saved), target_kbps=64.0)
    return {"session": session, "heard": found, "audio": saved}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """Reject unexpected Host headers and cross-origin browser requests."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host, origin = self.headers.get("Host"), self.headers.get("Origin")
        return host in hosts and origin in (None, f"http://{host}")

    def do_GET(self):
        url = urlparse(self.path)
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        if url.path == "/":
            page = pathlib.Path(__file__).with_name("page.html").read_text(encoding="utf-8")
            return self.reply(200, page, "text/html")
        if url.path == "/recall":
            memory = HearingMemory(str(ROOT / "memory.db"))
            try:
                hits = memory.recall(parse_qs(url.query).get("q", [""])[0])
            finally:
                memory.db.close()
            return self.reply(200, hits)
        return self.reply(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        if self.headers.get("Content-Type") != "audio/wav":
            return self.reply(415, {"error": "content type must be audio/wav"})
        if self.headers.get("X-Recording-Consent") != "granted":
            return self.reply(403, {"error": "explicit recording consent is required"})
        if url.path not in ("/train", "/hear"):
            return self.reply(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, {"error": "invalid content length"})
        if not 44 < size <= MAX_BYTES:
            return self.reply(413, {"error": "audio must be under 30 seconds"})
        try:
            with tempfile.TemporaryDirectory() as folder, LOCK:
                payload = self.rfile.read(size)
                if len(payload) != size:
                    return self.reply(400, {"error": "incomplete audio request"})
                path = pathlib.Path(folder) / "in.wav"
                path.write_bytes(payload)
                if url.path == "/train":
                    word = query.get("word", [""])[0].strip().lower()
                    if not word or len(word) > MAX_WORD_CHARS:
                        return self.reply(400, {"error": "word must contain 1 to 40 characters"})
                    return self.reply(200, train(word, str(path)))
                return self.reply(200, hear(str(path), query.get("save") == ["1"]))
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        except Exception:
            # Do not disclose local paths or implementation details to browser clients.
            return self.reply(500, {"error": "audio processing failed; inspect local server logs"})

def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
