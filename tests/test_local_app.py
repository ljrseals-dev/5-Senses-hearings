import io
import os
import sys
import wave
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
import unittest
from pathlib import Path
from unittest.mock import patch

from senses_hearing import local_app
from senses_hearing.memory import HearingMemory


class LocalAppTests(unittest.TestCase):
    def test_local_http_origin_and_consent_are_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            previous_root = local_app.ROOT
            local_app.ROOT = Path(folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), local_app.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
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


    def test_minicpm_backend_stays_disabled_without_verified_artifacts_and_license(self):
        manifest = Path(__file__).resolve().parents[1] / "models" / "minicpm-o-5.5" / "upstream-manifest.json"
        with patch.dict(
            os.environ,
            {"SENSES_HEARING_MINICPM_O_MANIFEST": str(manifest)},
            clear=True,
        ):
            statuses = local_app.backend_statuses()
        mini = statuses["minicpm-o"]
        self.assertFalse(mini["available"])
        self.assertEqual(mini["acceptance_status"], "NOT_RUN")
        self.assertEqual(mini["hardware_compatibility"], "NOT_TESTED")
        self.assertIn("license review", mini["reason"])
        self.assertNotIn("minicpm-o", local_app.available_backends())

    def test_cancel_endpoint_sets_event_and_deletes_inflight_session(self):
        with tempfile.TemporaryDirectory() as folder:
            previous_root = local_app.ROOT
            local_app.ROOT = Path(folder)
            request_id = "a" * 32
            session = "cancel-session"
            event = threading.Event()
            memory = HearingMemory(str(local_app.ROOT / "memory.db"))
            memory.add({
                "start": 0, "end": 1, "text": "temporary inferred output",
                "transcript_kind": "inferred", "source": "minicpm-o",
                "provenance": {"verified_transcript": False},
            }, session)
            memory.add_recording_reference(
                session, "ephemeral:sha256/" + ("b" * 64),
                sha256="b" * 64, retained=False,
                provenance={"retention": "not-retained"},
            )
            memory.close()
            local_app.ACTIVE_REQUESTS[request_id] = {"event": event, "session": session}
            server = ThreadingHTTPServer(("127.0.0.1", 0), local_app.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                request = urllib.request.Request(
                    base + "/api/cancel?request_id=" + request_id,
                    data=b"",
                    method="POST",
                )
                with urllib.request.urlopen(request) as response:
                    result = __import__("json").loads(response.read().decode("utf-8"))
                self.assertTrue(result["cancelled"])
                self.assertTrue(result["session_deleted"])
                self.assertTrue(event.is_set())
                memory = HearingMemory(str(local_app.ROOT / "memory.db"))
                self.assertEqual(memory.sessions(), [])
                self.assertEqual(memory.recording_references(session), [])
                memory.close()
            finally:
                local_app.ACTIVE_REQUESTS.pop(request_id, None)
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                local_app.ROOT = previous_root


    def test_concurrent_minicpm_request_is_rejected_without_side_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            previous_root = local_app.ROOT
            local_app.ROOT = Path(folder)
            local_app.ACTIVE_REQUESTS.clear()
            audio_buffer = io.BytesIO()
            with wave.open(audio_buffer, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\\x00\\x00" * 1600)
            payload = audio_buffer.getvalue()
            server = ThreadingHTTPServer(("127.0.0.1", 0), local_app.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            acquired = local_app.MINICPM_INFERENCE_LOCK.acquire(blocking=False)
            self.assertTrue(acquired)
            try:
                request = urllib.request.Request(
                    base + "/api/recognize?backend=minicpm-o",
                    data=payload,
                    headers={
                        "Content-Type": "audio/wav",
                        "X-Recording-Consent": "granted",
                        "X-Request-ID": "a" * 32,
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as busy:
                    urllib.request.urlopen(request)
                self.assertEqual(busy.exception.code, 429)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with local_app.ACTIVE_LOCK:
                        if "a" * 32 not in local_app.ACTIVE_REQUESTS:
                            break
                    time.sleep(0.01)
                with local_app.ACTIVE_LOCK:
                    self.assertNotIn("a" * 32, local_app.ACTIVE_REQUESTS)
                self.assertFalse((Path(folder) / "memory.db").exists())
            finally:
                local_app.MINICPM_INFERENCE_LOCK.release()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                local_app.ROOT = previous_root

    def test_optional_speaker_and_acoustic_models_are_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            capabilities = local_app.capability_statuses()
        self.assertFalse(capabilities["anonymous_speaker_diarization"]["available"])
        self.assertFalse(capabilities["acoustic_event_classification"]["available"])
        self.assertFalse(capabilities["anonymous_speaker_diarization"]["identity_claims"])

    def test_speaker_alignment_uses_overlap_and_preserves_unknown(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 2.0, "end": 3.0, "text": "unknown"},
        ]
        clusters = [
            {"start": 0.0, "end": 0.8, "speaker": "speaker_1", "raw_similarity": 0.91}
        ]
        aligned = local_app.attach_speaker_labels(segments, clusters)
        self.assertEqual(aligned[0]["speaker"], "speaker_1")
        self.assertEqual(aligned[1]["speaker"], "unknown")
        self.assertFalse(any(item.get("identity") for item in aligned))

    def test_acoustic_events_are_saved_as_inferred_not_transcripts(self):
        memory = HearingMemory()
        session = "acoustic-session"
        analysis = {
            "acoustic_events": [{
                "start": 0.0, "end": 1.5, "label": "Siren",
                "category": "alarms", "score": 0.88,
            }],
            "acoustic_model_hashes": {"model.safetensors": "a" * 64},
        }
        count = local_app.store_acoustic_events(memory, session, analysis)
        hits = memory.recall("Siren", session=session)
        self.assertEqual(count, 1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["transcript_kind"], "inferred")
        self.assertEqual(hits[0]["source"], "acoustic-classifier")
        self.assertIsNone(hits[0]["speaker"])
        self.assertIn("GTCRN/noise reduction not applied", hits[0]["provenance"]["preprocessing"])
        memory.close()
    def test_whisper_backend_advertised_only_when_model_directory_and_runtime_exist(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace()}), patch.dict(
                os.environ, {"SENSES_HEARING_WHISPER_MODEL": folder}, clear=True
            ):
                self.assertIn("faster-whisper", local_app.available_backends())


if __name__ == "__main__":
    unittest.main()
