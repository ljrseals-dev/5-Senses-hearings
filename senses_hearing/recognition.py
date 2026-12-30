"""Offline speech-recognition backends.

The Whisper adapter loads an already-installed CTranslate2/faster-whisper model
from a local directory only. It never resolves model names or downloads weights.
The legacy MFCC/DTW recognizer is exposed as a separate constrained-vocabulary
backend and is not general-purpose speech recognition.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

from . import asr


class RecognitionError(RuntimeError):
    """Raised when recognition cannot be completed safely."""


class BackendUnavailable(RecognitionError):
    """Raised when an optional backend dependency is not installed."""


def read_pcm16_wav(path: str | Path, *, sample_rate: int = 16000) -> np.ndarray:
    """Read mono PCM16 WAV as float32 samples without implicit resampling."""
    try:
        with wave.open(str(path), "rb") as stream:
            if stream.getcomptype() != "NONE":
                raise RecognitionError("compressed WAV input is not supported")
            if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                raise RecognitionError("audio must be mono 16-bit PCM WAV")
            if stream.getframerate() != sample_rate:
                raise RecognitionError(
                    f"audio must be {sample_rate} Hz; resample explicitly before recognition"
                )
            frame_count = stream.getnframes()
            frames = stream.readframes(frame_count)
            if len(frames) != frame_count * 2:
                raise RecognitionError("WAV payload is truncated")
    except (wave.Error, EOFError) as exc:
        raise RecognitionError("invalid WAV input") from exc
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if not samples.size:
        raise RecognitionError("audio is empty")
    if not np.isfinite(samples).all():
        raise RecognitionError("audio contains non-finite samples")
    return samples


class FasterWhisperBackend:
    """General-purpose local ASR backed by an installed faster-whisper model.

    model_path must be a local directory containing model.bin and config.json.
    Passing a model identifier or a missing path is rejected to prevent implicit
    network downloads. Language=None enables the model's language identification.
    """

    name = "faster-whisper"

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        num_workers: int = 1,
    ) -> None:
        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise RecognitionError(
                "Whisper model_path must be an existing local model directory; "
                "automatic model downloads are disabled"
            )
        required = ("model.bin", "config.json")
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            raise RecognitionError(
                "local Whisper model is incomplete; missing: " + ", ".join(missing)
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise BackendUnavailable(
                "install the optional faster-whisper dependencies to use this backend"
            ) from exc
        self.model_path = path.resolve()
        try:
            self.model = WhisperModel(
                str(self.model_path),
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                num_workers=num_workers,
            )
        except Exception as exc:
            raise RecognitionError("could not load the local Whisper model") from exc

    def transcribe(
        self,
        wav_path: str | Path,
        *,
        language: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        word_timestamps: bool = True,
    ) -> dict[str, Any]:
        if language is not None and (
            not isinstance(language, str) or len(language) not in (2, 3)
            or not language.isalpha()
        ):
            raise ValueError("language must be a two- or three-letter code, or None")
        if not isinstance(beam_size, int) or not 1 <= beam_size <= 10:
            raise ValueError("beam_size must be an integer from 1 to 10")
        audio = read_pcm16_wav(wav_path)
        try:
            segments_iter, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=beam_size,
                vad_filter=bool(vad_filter),
                word_timestamps=bool(word_timestamps),
            )
            segments = []
            for segment in segments_iter:
                start, end = float(segment.start), float(segment.end)
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                    raise RecognitionError("Whisper returned invalid segment timestamps")
                item = {
                    "start": start,
                    "end": end,
                    "text": str(segment.text).strip(),
                    "avg_logprob": float(segment.avg_logprob),
                    "no_speech_prob": float(segment.no_speech_prob),
                    "words": [],
                }
                if word_timestamps and getattr(segment, "words", None):
                    for word in segment.words:
                        item["words"].append({
                            "start": float(word.start),
                            "end": float(word.end),
                            "text": str(word.word),
                            "probability": float(word.probability),
                        })
                segments.append(item)
        except RecognitionError:
            raise
        except Exception as exc:
            raise RecognitionError("local Whisper transcription failed") from exc
        probability = getattr(info, "language_probability", None)
        return {
            "backend": self.name,
            "language": getattr(info, "language", None),
            "language_probability": (
                float(probability) if probability is not None else None
            ),
            "segments": segments,
        }


class VocabularyBackend:
    """Adapter for the existing speaker-dependent MFCC/DTW vocabulary recognizer."""

    name = "mfcc-dtw"

    def __init__(self, templates: list[tuple[str, np.ndarray]], *, reject: float = 6.0):
        if not templates:
            raise ValueError("at least one trained vocabulary template is required")
        if not math.isfinite(float(reject)) or reject < 0:
            raise ValueError("reject must be finite and non-negative")
        self.templates = templates
        self.reject = float(reject)

    @classmethod
    def from_file(cls, model_path: str | Path, *, reject: float = 6.0):
        return cls(asr.load(model_path), reject=reject)

    def transcribe(self, wav_path: str | Path) -> dict[str, Any]:
        audio = read_pcm16_wav(wav_path)
        segments = []
        for first, last in asr.utterances(audio):
            text = asr.recognize(audio[first:last], self.templates, self.reject)
            if text is not None:
                segments.append({
                    "start": first / asr.SR,
                    "end": last / asr.SR,
                    "text": text,
                    "recognition_kind": "constrained_vocabulary",
                })
        return {
            "backend": self.name,
            "language": None,
            "language_probability": None,
            "segments": segments,
        }


def create_backend(name: str, **options: Any):
    """Construct a backend by explicit name; no model is downloaded."""
    if name == "faster-whisper":
        return FasterWhisperBackend(**options)
    if name == "mfcc-dtw":
        return VocabularyBackend.from_file(**options)
    raise ValueError(f"unknown recognition backend: {name}")
