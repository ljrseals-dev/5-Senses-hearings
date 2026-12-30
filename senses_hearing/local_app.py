"""Local-only browser interface for offline hearing and provenance-safe memory."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import tempfile
import threading
import time
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import HearingMemory
from .recognition import create_backend, read_pcm16_wav
from .speaker import OnnxSpeakerEmbedder, SpeakerDiarizer
from .acoustic import LocalAudioEventClassifier
from .models.minicpm_o.adapter import (
    MiniCPMOAdapter,
    _hardware_inventory,
    _verify_network_isolation,
)
from .models.minicpm_o.manifest import ManifestError, verify_manifest
from .models.minicpm_o.runtime import RuntimeVerificationError, verify_runtime_build

ROOT = pathlib.Path.cwd()
MAX_BYTES = 44 + 16000 * 2 * 30
ACTIVE_REQUESTS: dict[str, dict] = {}
ACTIVE_LOCK = threading.Lock()
MINICPM_INFERENCE_LOCK = threading.Lock()


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audio_info(path: str | pathlib.Path) -> dict:
    source = pathlib.Path(path)
    with wave.open(str(source), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        duration = frames / sample_rate if sample_rate else 0.0
        compression = audio.getcomptype()
    if channels != 1 or sample_width != 2 or sample_rate != 16000 or compression != "NONE":
        raise ValueError("audio must be uncompressed mono 16 kHz PCM16 WAV")
    if duration <= 0:
        raise ValueError("audio duration must be positive")
    return {
        "sha256": _sha256(source),
        "duration_seconds": duration,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": sample_rate,
        "frames": frames,
        "format": "PCM16 WAV",
    }


def _latest_real_acceptance(
    report_dir: pathlib.Path,
    *,
    model_revision: str,
    runtime_revision: str,
    runtime_binary_sha256: str,
    artifact_hashes: dict,
) -> dict | None:
    if not report_dir.is_dir() or report_dir.is_symlink():
        return None
    for path in sorted(report_dir.glob("acceptance-*.json"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        manifest = report.get("manifest_verification") or {}
        runtime = report.get("runtime_verification") or {}
        inference = report.get("inference") or {}
        output = report.get("actual_output") or {}
        offline = report.get("offline_verification") or {}
        if (
            report.get("model_type") == "minicpm-o"
            and report.get("model_name") == "minicpm-o-5.5"
            and report.get("status") == "PASSED_WITH_LIMITATIONS"
            and manifest.get("status") == "VERIFIED"
            and manifest.get("model_revision") == model_revision
            and manifest.get("artifact_hashes") == artifact_hashes
            and runtime.get("runtime_revision") == runtime_revision
            and runtime.get("binary_sha256") == runtime_binary_sha256
            and offline.get("status") == "VERIFIED"
            and inference.get("returncode") == 0
            and float(inference.get("duration_seconds") or 0) > 0
            and isinstance(output.get("text"), str)
            and output["text"].strip()
            and output.get("transcript_verified") is False
        ):
            return report
    return None


def minicpm_o_status() -> dict:
    manifest_path = pathlib.Path(os.environ.get(
        "SENSES_HEARING_MINICPM_O_MANIFEST",
        ROOT / "models" / "minicpm-o-5.5" / "upstream-manifest.json",
    )).expanduser()
    runtime_value = os.environ.get("SENSES_HEARING_MINICPM_O_RUNTIME")
    runtime_path = pathlib.Path(runtime_value).expanduser() if runtime_value else None
    sidecar_value = os.environ.get("SENSES_HEARING_MINICPM_O_RUNTIME_BUILD_MANIFEST")
    sidecar_path = pathlib.Path(sidecar_value).expanduser() if sidecar_value else None
    status = {
        "available": False,
        "installation_status": "NOT_CONFIGURED",
        "model_revision": None,
        "runtime_revision": None,
        "hardware_compatibility": "NOT_TESTED",
        "acceptance_status": "NOT_RUN",
        "reason": "MiniCPM-o is optional and remains disabled until real acceptance passes.",
    }
    try:
        manifest = verify_manifest(manifest_path)
        status["model_revision"] = manifest.get("model_revision")
        status["runtime_revision"] = manifest.get("runtime_revision")
        status["license_review_status"] = manifest.get("license_review_status")
        status["artifact_count_verified"] = len(manifest.get("verified_artifacts", []))
        status["declared_artifact_count"] = manifest.get("declared_artifact_count")
        if manifest["status"] != "VERIFIED":
            status["installation_status"] = manifest["status"]
            blockers = []
            if manifest.get("license_review_status") != "APPROVED":
                blockers.append("model license review is not approved")
            if manifest.get("missing_artifacts"):
                blockers.append(f"{len(manifest['missing_artifacts'])} model artifacts are missing")
            if manifest.get("failures"):
                blockers.append(f"{len(manifest['failures'])} model artifact integrity failures")
            status["reason"] = "; ".join(blockers) or "model manifest is not verified"
            return status
    except (ManifestError, OSError) as exc:
        status["installation_status"] = "MANIFEST_INVALID_OR_MISSING"
        status["reason"] = str(exc)
        return status

    if runtime_path is None:
        status["installation_status"] = "RUNTIME_MISSING"
        status["reason"] = "set SENSES_HEARING_MINICPM_O_RUNTIME to the verified local O5 wrapper"
        return status
    try:
        runtime = verify_runtime_build(
            runtime_path,
            expected_revision=manifest["runtime_revision"],
            build_manifest_path=sidecar_path,
        )
    except (RuntimeVerificationError, OSError) as exc:
        status["installation_status"] = "RUNTIME_INVALID"
        status["reason"] = str(exc)
        return status

    offline = _verify_network_isolation()
    if offline.get("status") != "VERIFIED":
        status["installation_status"] = "OFFLINE_ISOLATION_BLOCKED"
        status["reason"] = offline.get("reason", "OS-level network denial could not be verified")
        return status

    report_dir = pathlib.Path(os.environ.get(
        "SENSES_HEARING_ACCEPTANCE_REPORT_DIR", ROOT / "acceptance-reports"
    )).expanduser()
    report = _latest_real_acceptance(
        report_dir,
        model_revision=manifest["model_revision"],
        runtime_revision=runtime["runtime_revision"],
        runtime_binary_sha256=runtime["binary_sha256"],
        artifact_hashes=manifest["artifact_hashes"],
    )
    if report is None:
        status["installation_status"] = "INSTALLED_NOT_ACCEPTED"
        status["reason"] = "a real successful offline acceptance report for these exact model/runtime hashes is required"
        return status

    current_hardware = _hardware_inventory(manifest_path.parent)
    tested_hardware = report.get("hardware") or {}
    host_keys = ("system", "machine", "ram_bytes", "gpu")
    if any(current_hardware.get(key) != tested_hardware.get(key) for key in host_keys):
        status["installation_status"] = "ACCEPTED_ON_DIFFERENT_HOST"
        status["acceptance_status"] = report["status"]
        status["hardware_compatibility"] = "HOST_MISMATCH"
        status["reason"] = "acceptance evidence belongs to a different hardware profile"
        return status

    status.update({
        "available": True,
        "installation_status": "READY",
        "acceptance_status": report["status"],
        "hardware_compatibility": "TESTED_ON_CURRENT_HOST_ONLY",
        "acceptance_report_timestamp": report.get("timestamp_utc"),
        "reason": "real local inference and strict offline verification recorded for this host",
    })
    return status


def backend_statuses() -> dict:
    statuses = {
        "mfcc-dtw": {
            "available": False,
            "installation_status": "MODEL_MISSING",
            "hardware_compatibility": "NOT_TESTED",
            "acceptance_status": "NOT_RUN",
            "reason": "configure a local words.json vocabulary",
        },
        "faster-whisper": {
            "available": False,
            "installation_status": "MODEL_MISSING",
            "hardware_compatibility": "NOT_TESTED",
            "acceptance_status": "NOT_RUN",
            "reason": "configure a local Faster-Whisper model directory",
        },
    }
    words = pathlib.Path(os.environ.get("SENSES_HEARING_WORDS_MODEL", ROOT / "words.json"))
    if words.is_file() and not words.is_symlink():
        statuses["mfcc-dtw"].update({
            "available": True,
            "installation_status": "READY",
            "reason": "local vocabulary found",
        })
    whisper_value = os.environ.get("SENSES_HEARING_WHISPER_MODEL")
    whisper = pathlib.Path(whisper_value).expanduser() if whisper_value else None
    if whisper is not None and whisper.is_dir() and not whisper.is_symlink():
        try:
            import faster_whisper  # noqa: F401
            statuses["faster-whisper"].update({
                "available": True,
                "installation_status": "READY",
                "reason": "local Faster-Whisper model and runtime found",
            })
        except ImportError:
            statuses["faster-whisper"]["reason"] = "faster-whisper package is not installed"
    statuses["minicpm-o"] = minicpm_o_status()
    return statuses


def available_backends() -> list[str]:
    return [name for name, status in backend_statuses().items() if status["available"]]


def capability_statuses() -> dict:
    speaker = {
        "available": False,
        "installation_status": "MODEL_MISSING",
        "reason": "set SENSES_HEARING_SPEAKER_MODEL to a local CAM++-compatible ONNX embedding model",
        "identity_claims": False,
    }
    speaker_value = os.environ.get("SENSES_HEARING_SPEAKER_MODEL")
    if speaker_value:
        path = pathlib.Path(speaker_value).expanduser()
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".onnx":
            speaker["installation_status"] = "INVALID_MODEL_PATH"
            speaker["reason"] = "speaker model must be a regular local .onnx file, not a symlink"
        else:
            try:
                import onnxruntime  # noqa: F401
                speaker.update({
                    "available": True,
                    "installation_status": "CONFIGURED_NOT_VALIDATED",
                    "model_sha256": _sha256(path),
                    "reason": "local ONNX file configured; embedding architecture is validated only when inference runs",
                })
            except ImportError:
                speaker["installation_status"] = "DEPENDENCY_MISSING"
                speaker["reason"] = "install optional onnxruntime to enable anonymous speaker clustering"

    acoustic = {
        "available": False,
        "installation_status": "MODEL_MISSING",
        "reason": "set SENSES_HEARING_ACOUSTIC_MODEL to a local safetensors classifier directory",
    }
    acoustic_value = os.environ.get("SENSES_HEARING_ACOUSTIC_MODEL")
    if acoustic_value:
        path = pathlib.Path(acoustic_value).expanduser()
        config = path / "config.json"
        weights = path / "model.safetensors"
        if path.is_symlink() or not path.is_dir() or config.is_symlink() or weights.is_symlink() or not config.is_file() or not weights.is_file():
            acoustic["installation_status"] = "INVALID_MODEL_PATH"
            acoustic["reason"] = "acoustic model requires a regular local directory with config.json and model.safetensors"
        else:
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
                acoustic.update({
                    "available": True,
                    "installation_status": "CONFIGURED_NOT_VALIDATED",
                    "model_hashes": {
                        "config.json": _sha256(config),
                        "model.safetensors": _sha256(weights),
                    },
                    "reason": "local safetensors model configured; model loading is validated only when inference runs",
                })
            except ImportError:
                acoustic["installation_status"] = "DEPENDENCY_MISSING"
                acoustic["reason"] = "install optional torch and transformers to enable local acoustic classification"
    return {
        "anonymous_speaker_diarization": speaker,
        "acoustic_event_classification": acoustic,
    }


def attach_speaker_labels(segments: list[dict], clusters: list[dict], *, min_overlap_ratio: float = 0.25) -> list[dict]:
    """Attach anonymous session-local cluster labels by temporal overlap only."""
    output = []
    for segment in segments:
        item = dict(segment)
        duration = max(0.0, float(item.get("end", 0.0)) - float(item.get("start", 0.0)))
        best = None
        best_ratio = 0.0
        for cluster in clusters:
            overlap = max(
                0.0,
                min(float(item.get("end", 0.0)), float(cluster.get("end", 0.0)))
                - max(float(item.get("start", 0.0)), float(cluster.get("start", 0.0))),
            )
            ratio = overlap / duration if duration > 0 else 0.0
            if ratio > best_ratio:
                best, best_ratio = cluster, ratio
        if best is not None and best_ratio >= min_overlap_ratio:
            item["speaker"] = str(best["speaker"])
            item["speaker_cluster_overlap_ratio"] = best_ratio
            item["speaker_cluster_raw_similarity"] = best.get("raw_similarity")
        else:
            item["speaker"] = "unknown"
        output.append(item)
    return output


def analyze_audio(path: str | pathlib.Path, *, speaker_enabled: bool = False, acoustic_enabled: bool = False) -> dict:
    """Run explicitly selected local-only auxiliary analysis; never denoise or identify people."""
    analysis = {
        "speaker_segments": [],
        "acoustic_events": [],
        "speaker_model_sha256": None,
        "acoustic_model_hashes": {},
        "errors": {},
        "speaker_identity_claims": False,
    }
    samples = read_pcm16_wav(path) if speaker_enabled else None
    if speaker_enabled:
        model_path = pathlib.Path(os.environ["SENSES_HEARING_SPEAKER_MODEL"]).expanduser()
        try:
            embedder = OnnxSpeakerEmbedder(model_path)
            diarizer = SpeakerDiarizer(embedder)
            analysis["speaker_segments"] = diarizer.diarize(samples)
            analysis["speaker_model_sha256"] = _sha256(model_path)
        except Exception as exc:
            analysis["errors"]["anonymous_speaker_diarization"] = str(exc)
    if acoustic_enabled:
        model_path = pathlib.Path(os.environ["SENSES_HEARING_ACOUSTIC_MODEL"]).expanduser()
        try:
            classifier = LocalAudioEventClassifier(model_path, device="cpu")
            analysis["acoustic_events"] = classifier.classify_wav(path)
            analysis["acoustic_model_hashes"] = {
                "config.json": _sha256(model_path / "config.json"),
                "model.safetensors": _sha256(model_path / "model.safetensors"),
            }
        except Exception as exc:
            analysis["errors"]["acoustic_event_classification"] = str(exc)
    return analysis


def store_acoustic_events(memory: HearingMemory, session: str, analysis: dict) -> int:
    """Persist acoustic labels as separate inferred records, never as transcripts."""
    count = 0
    for event in analysis.get("acoustic_events", []):
        memory.add({
            "start": event["start"],
            "end": event["end"],
            "text": f"Acoustic event: {event['label']} ({event['category']})",
            "transcript_kind": "inferred",
            "speaker": None,
            "source": "acoustic-classifier",
            "provenance": {
                "event_type": "acoustic_event",
                "label": event["label"],
                "category": event["category"],
                "raw_score": event["score"],
                "model_hashes": analysis.get("acoustic_model_hashes", {}),
                "preprocessing": "none; GTCRN/noise reduction not applied",
            },
        }, session)
        count += 1
    return count


def recognize_wav(
    path: str,
    backend_name: str,
    language: str | None,
    cancel_event: threading.Event | None = None,
) -> dict:
    if backend_name == "minicpm-o":
        manifest_path = os.environ.get(
            "SENSES_HEARING_MINICPM_O_MANIFEST",
            str(ROOT / "models" / "minicpm-o-5.5" / "upstream-manifest.json"),
        )
        runtime_path = os.environ.get("SENSES_HEARING_MINICPM_O_RUNTIME")
        sidecar_path = os.environ.get("SENSES_HEARING_MINICPM_O_RUNTIME_BUILD_MANIFEST")
        adapter = MiniCPMOAdapter(
            manifest_path=manifest_path,
            runtime_path=runtime_path,
            runtime_build_manifest=sidecar_path,
            timeout_seconds=float(os.environ.get("SENSES_HEARING_MINICPM_O_TIMEOUT", "3600")),
        )
        return adapter.infer(
            path,
            offline=True,
            context_size=int(os.environ.get("SENSES_HEARING_MINICPM_O_CONTEXT_SIZE", "4096")),
            gpu_layers=int(os.environ.get("SENSES_HEARING_MINICPM_O_GPU_LAYERS", "0")),
            cancel_event=cancel_event,
        )
    if backend_name == "faster-whisper":
        model_path = os.environ.get("SENSES_HEARING_WHISPER_MODEL")
        if not model_path:
            raise ValueError("configure SENSES_HEARING_WHISPER_MODEL with a local model directory")
        backend = create_backend("faster-whisper", model_path=model_path)
        return backend.transcribe(path, language=language or None)
    if backend_name == "mfcc-dtw":
        model_path = os.environ.get("SENSES_HEARING_WORDS_MODEL", str(ROOT / "words.json"))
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
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        url = urlparse(self.path)
        if url.path == "/":
            page = pathlib.Path(__file__).with_name("app.html").read_text(encoding="utf-8")
            return self.reply(200, page, "text/html")
        if url.path == "/api/config":
            statuses = backend_statuses()
            return self.reply(200, {
                "backends": [name for name, status in statuses.items() if status["available"]],
                "backend_statuses": statuses,
                "capability_statuses": capability_statuses(),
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

        if url.path == "/api/cancel":
            request_id = query.get("request_id", [""])[0]
            if not request_id:
                return self.reply(400, {"error": "request_id is required"})
            with ACTIVE_LOCK:
                entry = ACTIVE_REQUESTS.get(request_id)
                if entry:
                    entry["event"].set()
                    session = entry.get("session")
                else:
                    session = None
            deleted = False
            if session:
                memory = HearingMemory(str(ROOT / "memory.db"))
                try:
                    memory.delete_session(session)
                    deleted = True
                finally:
                    memory.close()
            return self.reply(200, {"cancelled": bool(entry), "session_deleted": deleted})

        if url.path == "/api/forget":
            session = query.get("session", [""])[0]
            if not session:
                return self.reply(400, {"error": "session is required"})
            memory = HearingMemory(str(ROOT / "memory.db"))
            try:
                model_runs = len(memory.model_runs(session))
                recording_refs = len(memory.recording_references(session))
                deleted_segments = memory.delete_session(session)
                return self.reply(200, {
                    "deleted_segments": deleted_segments,
                    "deleted_model_runs": model_runs,
                    "deleted_recording_references": recording_refs,
                    "raw_audio_retained": False,
                })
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

        request_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex
        if not re.fullmatch(r"[A-Fa-f0-9-]{16,64}", request_id):
            return self.reply(400, {"error": "invalid request id"})
        cancel_event = threading.Event()
        with ACTIVE_LOCK:
            if request_id in ACTIVE_REQUESTS:
                return self.reply(409, {"error": "request id is already active"})
            ACTIVE_REQUESTS[request_id] = {"event": cancel_event, "session": None}

        minicpm_lock_acquired = False
        try:
            payload = self.rfile.read(size)
            if len(payload) != size:
                return self.reply(400, {"error": "incomplete audio request"})
            if cancel_event.is_set():
                return self.reply(409, {"error": "request cancelled; no data stored"})

            backend = query.get("backend", ["faster-whisper"])[0]
            if backend == "minicpm-o":
                if not MINICPM_INFERENCE_LOCK.acquire(blocking=False):
                    return self.reply(429, {"error": "MiniCPM-o runtime is busy; one local inference at a time"})
                minicpm_lock_acquired = True
            language = query.get("language", ["auto"])[0]
            if language == "auto":
                language = None
            with tempfile.TemporaryDirectory() as folder:
                wav = pathlib.Path(folder) / "capture.wav"
                wav.write_bytes(payload)
                audio = _audio_info(wav)
                speaker_enabled = query.get("speaker_diarization", ["0"])[0] == "1"
                acoustic_enabled = query.get("acoustic_classification", ["0"])[0] == "1"
                capabilities = capability_statuses()
                if speaker_enabled and not capabilities["anonymous_speaker_diarization"]["available"]:
                    return self.reply(503, {"error": capabilities["anonymous_speaker_diarization"]["reason"]})
                if acoustic_enabled and not capabilities["acoustic_event_classification"]["available"]:
                    return self.reply(503, {"error": capabilities["acoustic_event_classification"]["reason"]})
                result = recognize_wav(str(wav), backend, language, cancel_event)

                if cancel_event.is_set() or result.get("status") == "CANCELLED":
                    return self.reply(409, {"error": "request cancelled; no data stored"})
                if backend == "minicpm-o":
                    if result.get("status") not in ("PASSED", "PASSED_WITH_LIMITATIONS"):
                        return self.reply(503, {
                            "error": result.get("reason", "MiniCPM-o inference did not pass"),
                            "acceptance_status": result.get("status", "BLOCKED"),
                            "model_revision": (result.get("manifest_verification") or {}).get("model_revision"),
                        })
                    output = (result.get("actual_output") or {}).get("text")
                    manifest = result.get("manifest_verification") or {}
                    runtime = result.get("runtime_verification") or {}
                    inference = result.get("inference") or {}
                    if not isinstance(output, str) or not output.strip():
                        return self.reply(502, {"error": "MiniCPM-o returned no audio-understanding text"})
                    analysis = analyze_audio(
                        wav,
                        speaker_enabled=speaker_enabled,
                        acoustic_enabled=acoustic_enabled,
                    )
                    if cancel_event.is_set():
                        return self.reply(409, {"error": "request cancelled; auxiliary analysis discarded"})
                    session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
                    memory = HearingMemory(str(ROOT / "memory.db"))
                    try:
                        memory.add_recording_reference(
                            session,
                            f"ephemeral:sha256/{audio['sha256']}",
                            sha256=audio["sha256"],
                            retained=False,
                            provenance={"retention": "not-retained", "source": "local-microphone"},
                        )
                        acceptance_record = {
                            "status": result["status"],
                            "timestamp_utc": result.get("timestamp_utc"),
                            "model_revision": manifest.get("model_revision"),
                            "runtime_revision": runtime.get("runtime_revision"),
                            "quantization": manifest.get("quantization"),
                            "artifact_hashes": manifest.get("artifact_hashes", {}),
                            "audio": audio,
                            "hardware": result.get("hardware"),
                            "offline_verification": result.get("offline_verification"),
                            "inference": {
                                "duration_seconds": inference.get("duration_seconds"),
                                "real_time_factor": inference.get("real_time_factor"),
                                "peak_rss_bytes": inference.get("peak_rss_bytes"),
                                "returncode": inference.get("returncode"),
                            },
                            "actual_output": {
                                "kind": "audio_understanding_response",
                                "text": output,
                                "transcript_verified": False,
                            },
                            "reproducibility": result.get("reproducibility"),
                        }
                        settings = {
                            "context_size": (result.get("reproducibility") or {}).get("context_size"),
                            "gpu_layers": (result.get("reproducibility") or {}).get("gpu_layers"),
                            "offline": True,
                            "audio_format": audio["format"],
                        }
                        speaker_uncertainty = {
                            "status": "anonymous_clusters_only" if analysis["speaker_segments"] else "unknown",
                            "identity_claim": False,
                            "enrollment_authorized": False,
                            "clusters": analysis["speaker_segments"],
                            "embedding_model_sha256": analysis["speaker_model_sha256"],
                            "analysis_errors": analysis["errors"],
                        }
                        run_id = memory.add_model_run(
                            session,
                            model_name="minicpm-o-5.5",
                            model_revision=manifest["model_revision"],
                            runtime_revision=runtime["runtime_revision"],
                            artifact_hashes=manifest["artifact_hashes"],
                            source_audio_sha256=audio["sha256"],
                            audio_duration_seconds=audio["duration_seconds"],
                            inference_duration_seconds=inference["duration_seconds"],
                            real_time_factor=inference.get("real_time_factor"),
                            peak_rss_bytes=inference.get("peak_rss_bytes"),
                            inference_settings=settings,
                            speaker_uncertainty=speaker_uncertainty,
                            acceptance_record=acceptance_record,
                        )
                        run = next(item for item in memory.model_runs(session) if item["id"] == run_id)
                        memory.add_model_output(
                            session,
                            output,
                            audio_duration_seconds=audio["duration_seconds"],
                            source_audio_sha256=audio["sha256"],
                            model_run_id=run_id,
                            model_run_key=run["run_key"],
                            provenance={
                                "model_revision": manifest["model_revision"],
                                "runtime_revision": runtime["runtime_revision"],
                                "artifact_hashes": manifest["artifact_hashes"],
                                "inference_settings": settings,
                                "speaker_uncertainty": speaker_uncertainty,
                            },
                        )
                        acoustic_records = store_acoustic_events(memory, session, analysis)
                        with ACTIVE_LOCK:
                            entry = ACTIVE_REQUESTS.get(request_id)
                            if entry:
                                entry["session"] = session
                        if cancel_event.is_set():
                            memory.delete_session(session)
                            return self.reply(409, {"error": "consent withdrawn; generated output and provenance deleted"})
                    except Exception:
                        memory.delete_session(session)
                        raise
                    finally:
                        memory.close()
                    return self.reply(200, {
                        "session": session,
                        "backend": "minicpm-o",
                        "kind": "audio_understanding_response",
                        "output": output,
                        "transcript_verified": False,
                        "acceptance": acceptance_record,
                        "speaker_segments": analysis["speaker_segments"],
                        "acoustic_events": analysis["acoustic_events"],
                        "acoustic_records_stored": acoustic_records,
                        "analysis_errors": analysis["errors"],
                        "speaker_identity_claims": False,
                    })

                analysis = analyze_audio(
                    wav,
                    speaker_enabled=speaker_enabled,
                    acoustic_enabled=acoustic_enabled,
                )
                if cancel_event.is_set():
                    return self.reply(409, {"error": "request cancelled; auxiliary analysis discarded"})
                if speaker_enabled:
                    result["speaker_segments"] = analysis["speaker_segments"]
                    result["segments"] = attach_speaker_labels(result.get("segments", []), analysis["speaker_segments"])
                result["acoustic_events"] = analysis["acoustic_events"]
                result["analysis_errors"] = analysis["errors"]
                result["speaker_identity_claims"] = False
                if cancel_event.is_set():
                    return self.reply(409, {"error": "request cancelled; no data stored"})
                session = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
                memory = HearingMemory(str(ROOT / "memory.db"))
                try:
                    memory.add_recording_reference(
                        session,
                        f"ephemeral:sha256/{audio['sha256']}",
                        sha256=audio["sha256"],
                        retained=False,
                        provenance={"retention": "not-retained", "source": "local-microphone"},
                    )
                    for segment in result["segments"]:
                        record = {
                            "start": segment["start"],
                            "end": segment["end"],
                            "text": segment["text"],
                            "transcript_kind": "recognized",
                            "language": result.get("language"),
                            "speaker": segment.get("speaker"),
                            "source": "local-microphone",
                            "provenance": {"backend": result["backend"], "audio_sha256": audio["sha256"]},
                        }
                        if "avg_logprob" in segment:
                            record["raw_confidence"] = segment["avg_logprob"]
                        memory.add(record, session)
                    acoustic_records = store_acoustic_events(memory, session, analysis)
                    with ACTIVE_LOCK:
                        entry = ACTIVE_REQUESTS.get(request_id)
                        if entry:
                            entry["session"] = session
                    if cancel_event.is_set():
                        memory.delete_session(session)
                        return self.reply(409, {"error": "consent withdrawn; transcript and provenance deleted"})
                except Exception:
                    memory.delete_session(session)
                    raise
                finally:
                    memory.close()
                return self.reply(200, {"session": session, "backend": backend, "acoustic_records_stored": acoustic_records, **result})
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        except Exception:
            return self.reply(500, {"error": "local recognition failed; inspect local server logs"})
        finally:
            if minicpm_lock_acquired:
                MINICPM_INFERENCE_LOCK.release()
            with ACTIVE_LOCK:
                ACTIVE_REQUESTS.pop(request_id, None)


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
