"""Authenticated-by-local-origin browser interface for local auditory workflows."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import HearingMemory
from .recognition import create_backend

ROOT = pathlib.Path.cwd()
MAX_BYTES = 44 + 16000 * 2 * 30


def available_backends() -> list[str]:
    options = []
    words = pathlib.Path(os.environ.get("SENSES_HEARING_WORDS_MODEL", ROOT / "words.json"))
    if words.is_file():
        options.append("mfcc-dtw")
    whisper_value = os.environ.get("SENSES_HEARING_WHISPER_MODEL")
    whisper = pathlib.Path(whisper_value).expanduser() if whisper_value else None
    if whisper is not None and whisper.is_dir():
        try:
            import faster_whisper  # noqa: F401
            options.append("faster-whisper")
        except ImportError:
            pass
    return options


def recognize_wav(path: str, backend_name: str, language: str | None) -> dict:
    if backend_name == "faster-whisper":
        model_path = os.environ.get("SENSES_HEARING_WHISPER_MODEL")
        if not model_path:
            raise ValueError("configure SENSES_HEARING_WHISPER_MODEL with a local model directory")
        backend = create_backend("faster-whisper", model_path=model_path)
        return backend.transcribe(path, language=language or None)
    if backend_name == "mfcc-dtw":
        model_path = os.environ.get(
            "SENSES_HEARING_WORDS_MODEL", str(ROOT / "words.json")
        )
        if not pathlib.Path(model_path).is_file():
            raise ValueError("teach vocabulary first or configure SENSES_HEARING_WORDS_MODEL")
        backend = create_backend("mfcc-dtw", model_path=model_path)
        return backend.transcribe(path)
    raise ValueError("recognition backend is not available")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self) -> bool:
        port = self.server.server_address[1]
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        return host in allowed and origin in (None, f"http://{host}")

    def reply(self, code: int, body, content_type: str = "application/json"):
        if isinstance(body, bytes):
            data = body
        elif content_type.startswith("application/json"):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        else:
            data = str(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        url = urlparse(self.path)
        if url.path == "/":
            page = pathlib.Path(__file__).with_name("app.html").read_text(encoding="utf-8")
            return self.reply(200, page, "text/html")
        if url.path == "/api/config":
            return self.reply(200, {
                "backends": available_backends(),
                "languages": ["auto", "en", "es", "fr", "de", "it", "pt", "zh", "ja", "ko", "ar", "ru"],
                "max_seconds": 30,
            })
        memory = HearingMemory(str(ROOT / "memory.db"))
        try:
            if url.path == "/api/sessions":
                return self.reply(200, memory.sessions())
            if url.path == "/api/recall":
                query = parse_qs(url.query)
                hits = memory.recall(
                    query.get("q", [""])[0],
                    session=query.get("session", [None])[0],
                    speaker=query.get("speaker", [None])[0],
                )
                return self.reply(200, hits)
            if url.path == "/api/export":
                session = parse_qs(url.query).get("session", [None])[0]
                with tempfile.TemporaryDirectory() as folder:
                    output = pathlib.Path(folder) / "export.jsonl"
                    memory.export_jsonl(output, session=session)
                    data = output.read_bytes()
                return self.reply(200, data, "application/x-ndjson")
            return self.reply(404, {"error": "not found"})
        finally:
            memory.close()

    def do_POST(self):
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/forget":
            session = query.get("session", [""])[0]
            if not session:
                return self.reply(400, {"error": "session is required"})
            memory = HearingMemory(str(ROOT / "memory.db"))
            try:
                return self.reply(200, {"deleted_segments": memory.delete_session(session)})
            finally:
                memory.close()
        if url.path != "/api/recognize":
            return self.reply(404, {"error": "not found"})
        if self.headers.get("Content-Type") != "audio/wav":
            return self.reply(415, {"error": "content type must be audio/wav"})
        if self.headers.get("X-Recording-Consent") != "granted":
            return self.reply(403, {"error": "explicit recording consent is required"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, {"error": "invalid content length"})
        if not 44 < size <= MAX_BYTES:
            return self.reply(413, {"error": "audio must be under 30 seconds"})
        try:
            payload = self.rfile.read(size)
            if len(payload) != size:
                return self.reply(400, {"error": "incomplete audio request"})
            backend = query.get("backend", ["faster-whisper"])[0]
            language = query.get("language", ["auto"])[0]
            if language == "auto":
                language = None
            with tempfile.TemporaryDirectory() as folder:
                wav = pathlib.Path(folder) / "capture.wav"
                wav.write_bytes(payload)
                result = recognize_wav(str(wav), backend, language)
            session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
            memory = HearingMemory(str(ROOT / "memory.db"))
            try:
                for segment in result["segments"]:
                    record = {
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": segment["text"],
                        "transcript_kind": "recognized",
                        "language": result.get("language"),
                        "speaker": segment.get("speaker"),
                        "source": "local-microphone",
                        "provenance": {"backend": result["backend"]},
                    }
                    if "avg_logprob" in segment:
                        record["raw_confidence"] = segment["avg_logprob"]
                    memory.add(record, session)
            finally:
                memory.close()
            return self.reply(200, {"session": session, **result})
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        except Exception:
            return self.reply(500, {"error": "local recognition failed; inspect local server logs"})


def main():
    port = int(os.environ.get("SENSES_HEARING_PORT", "8080"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
