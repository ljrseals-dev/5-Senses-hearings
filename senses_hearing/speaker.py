"""Local speaker embeddings, explicit enrollment and anonymous diarization."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .recognition import read_pcm16_wav


class SpeakerError(RuntimeError):
    pass


def _normalized(vector: Any) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    if value.size == 0 or not np.isfinite(value).all():
        raise ValueError("speaker embedding must be a non-empty finite vector")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("speaker embedding must not be a zero vector")
    return value / norm


class OnnxSpeakerEmbedder:
    """Load a local ONNX embedding model; no pickle or remote model loading."""

    def __init__(self, model_path: str | Path, *, providers: list[str] | None = None):
        path = Path(model_path).expanduser()
        if not path.is_file() or path.suffix.lower() != ".onnx":
            raise SpeakerError("speaker model must be an existing local .onnx file")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise SpeakerError("install optional onnxruntime for speaker embeddings") from exc
        self.model_path = path.resolve()
        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=providers or ["CPUExecutionProvider"],
            )
            inputs = self.session.get_inputs()
            if len(inputs) != 1:
                raise SpeakerError("speaker ONNX model must expose exactly one input")
            self.input_name = inputs[0].name
        except SpeakerError:
            raise
        except Exception as exc:
            raise SpeakerError("could not load local ONNX speaker model") from exc

    def embed(self, samples: np.ndarray) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size < 8000 or not np.isfinite(audio).all():
            raise ValueError("speaker audio must contain at least 0.5 seconds of finite samples")
        try:
            outputs = self.session.run(None, {self.input_name: audio[None, :]})
            return _normalized(outputs[0])
        except Exception as exc:
            raise SpeakerError("speaker embedding inference failed") from exc

    def embed_wav(self, path: str | Path) -> np.ndarray:
        return self.embed(read_pcm16_wav(path))


class SpeakerRegistry:
    """Persist user-chosen speaker labels; never assigns real-world identities."""

    def __init__(self, database: sqlite3.Connection):
        self.db = database
        self.db.row_factory = sqlite3.Row
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS speaker_enrollments (
                label TEXT PRIMARY KEY,
                embedding_json TEXT NOT NULL,
                consent INTEGER NOT NULL CHECK (consent=1),
                updated_at TEXT NOT NULL
            )
        """)
        self.db.commit()

    def enroll(self, label: str, embedding: Any, *, explicit_consent: bool) -> None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("speaker label must be a non-empty user-chosen label")
        if explicit_consent is not True:
            raise PermissionError("explicit enrollment consent is required")
        vector = _normalized(embedding)
        with self.db:
            self.db.execute(
                """INSERT INTO speaker_enrollments(label,embedding_json,consent,updated_at)
                   VALUES(?,?,1,?)
                   ON CONFLICT(label) DO UPDATE SET
                   embedding_json=excluded.embedding_json, consent=1,
                   updated_at=excluded.updated_at""",
                (label.strip(), json.dumps(vector.tolist()),
                 datetime.now(timezone.utc).isoformat()),
            )

    def remove(self, label: str) -> bool:
        with self.db:
            cur = self.db.execute("DELETE FROM speaker_enrollments WHERE label=?", (label,))
            return cur.rowcount > 0

    def labels(self) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT label FROM speaker_enrollments ORDER BY label"
        ).fetchall()]

    def identify(self, embedding: Any, *, threshold: float = 0.78,
                 min_margin: float = 0.05) -> dict:
        if not math.isfinite(float(threshold)) or not -1 <= threshold <= 1:
            raise ValueError("threshold must be finite and between -1 and 1")
        if not math.isfinite(float(min_margin)) or min_margin < 0:
            raise ValueError("min_margin must be finite and non-negative")
        probe = _normalized(embedding)
        rows = self.db.execute(
            "SELECT label,embedding_json FROM speaker_enrollments ORDER BY label"
        ).fetchall()
        scored = []
        for row in rows:
            enrolled = _normalized(json.loads(row["embedding_json"]))
            if enrolled.shape != probe.shape:
                continue
            scored.append((float(np.dot(probe, enrolled)), row["label"]))
        scored.sort(reverse=True)
        if not scored:
            return {"speaker": "unknown", "matched": False,
                    "similarity": None, "margin": None}
        best_score, best_label = scored[0]
        margin = best_score - scored[1][0] if len(scored) > 1 else best_score + 1.0
        matched = best_score >= threshold and margin >= min_margin
        return {
            "speaker": best_label if matched else "unknown",
            "matched": matched,
            "similarity": best_score,
            "margin": margin,
        }


class SpeakerDiarizer:
    """Anonymous sliding-window diarization from caller-supplied local embeddings.

    Cluster labels are session-local labels (speaker_1, speaker_2, ...), not
    names or identities. Similarity values are raw cosine similarities.
    """

    def __init__(self, embedder: Any, *, window_seconds: float = 1.5,
                 hop_seconds: float = 0.75, similarity_threshold: float = 0.72):
        if not math.isfinite(window_seconds) or window_seconds < 0.5:
            raise ValueError("window_seconds must be at least 0.5")
        if not math.isfinite(hop_seconds) or hop_seconds <= 0:
            raise ValueError("hop_seconds must be positive")
        if not math.isfinite(similarity_threshold) or not -1 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between -1 and 1")
        self.embedder = embedder
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        self.similarity_threshold = similarity_threshold

    def diarize(self, samples: np.ndarray, *, sample_rate: int = 16000) -> list[dict]:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sample_rate != 16000 or not np.isfinite(audio).all():
            raise ValueError("diarization requires finite 16 kHz mono samples")
        window = int(self.window_seconds * sample_rate)
        hop = int(self.hop_seconds * sample_rate)
        if len(audio) < window:
            if len(audio) < sample_rate // 2:
                return []
            starts = [0]
        else:
            starts = list(range(0, len(audio) - window + 1, hop))
            last = len(audio) - window
            if starts[-1] != last:
                starts.append(last)
        centroids: list[np.ndarray] = []
        assignments = []
        for first in starts:
            last = min(len(audio), first + window)
            vector = _normalized(self.embedder.embed(audio[first:last]))
            scores = [
                float(np.dot(vector, centroid)) if centroid.shape == vector.shape else -1.0
                for centroid in centroids
            ]
            if scores and max(scores) >= self.similarity_threshold:
                index = int(np.argmax(scores))
                centroids[index] = _normalized(centroids[index] + vector)
                similarity = scores[index]
            else:
                centroids.append(vector)
                index = len(centroids) - 1
                similarity = 1.0
            assignments.append({
                "start": first / sample_rate,
                "end": last / sample_rate,
                "speaker": f"speaker_{index + 1}",
                "raw_similarity": similarity,
            })
        merged = []
        for item in assignments:
            if merged and merged[-1]["speaker"] == item["speaker"]:
                merged[-1]["end"] = item["end"]
                merged[-1]["raw_similarity"] = min(
                    merged[-1]["raw_similarity"], item["raw_similarity"]
                )
            else:
                merged.append(dict(item))
        return merged

    def diarize_wav(self, path: str | Path) -> list[dict]:
        return self.diarize(read_pcm16_wav(path))
